"""单进程后台推理循环。应用线程管理消费者，独立线程串行驱动编排器。"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from enum import Enum, auto
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import perf_counter
from typing import Generic, TypeVar

import torch

from nano_vllm_omni.entrypoints.client_request_state import ClientRequestState, dispatch_messages
from nano_vllm_omni.pipeline import OmniPipeline
from nano_vllm_omni.request import OutputMessage, RequestStatus

Req = TypeVar("Req")
Res = TypeVar("Res")


class EngineState(Enum):
    """引擎只启动一次，关闭后不再接受命令。"""

    CREATED = auto()
    RUNNING = auto()
    STOPPING = auto()
    STOPPED = auto()
    FAILED = auto()


@dataclass(frozen=True, slots=True)
class SubmitRequest(Generic[Req]):
    """原始请求在推理线程内转换为阶段输入。"""

    req_id: str
    request: Req
    cancelled: Event


@dataclass(frozen=True, slots=True)
class AbortRequest:
    """在调度步之间取消一条请求。"""

    req_id: str


@dataclass(frozen=True, slots=True)
class Shutdown:
    """唤醒空闲线程，停止调度。"""


EngineCommand = SubmitRequest[Req] | AbortRequest | Shutdown


@dataclass(slots=True)
class _InFlight:
    """消费者可能先因溢出退出，后台确认结束后才释放 ID 和容量。"""

    client: ClientRequestState
    cancelled: Event = field(default_factory=Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)


class EngineLoop(Generic[Req, Res]):
    """在同一个事件循环内启动、提交和关闭。提交后的输入在收到终态前不可修改。"""

    def __init__(self, pipeline: OmniPipeline[Req, Res], *, max_outputs: int = 64,
                 max_requests: int = 256, commands_per_step: int = 16) -> None:
        if any(type(n) is not int or n <= 0 for n in (max_outputs, max_requests, commands_per_step)):
            raise ValueError("队列容量、请求上限和每轮命令数必须为正整数")
        self.pipeline = pipeline
        self._orch = pipeline.orchestrator
        self._max_outputs = max_outputs
        self._max_requests = max_requests
        self._commands_per_step = commands_per_step
        self._commands: SimpleQueue[EngineCommand[Req]] = SimpleQueue()
        self._stop = Event()
        self._thread = Thread(target=self._run, name="nano-omni-engine", daemon=True)
        self._state = EngineState.CREATED
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready: asyncio.Future[None]
        self._clients: dict[str, ClientRequestState] = {}
        self._inflight: dict[str, _InFlight] = {}
        self._failure: Exception | None = None

    @property
    def state(self) -> EngineState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._state is EngineState.RUNNING

    def _check_loop(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("请在启动引擎的事件循环中操作")

    async def start(self) -> None:
        """等待推理线程获得编排器独占权。"""
        if self._loop is not None or self.state is not EngineState.CREATED:
            raise RuntimeError("引擎不能重复启动")
        self._loop = asyncio.get_running_loop()
        self._ready = self._loop.create_future()
        try:
            self._thread.start()
            await self._ready
        except asyncio.CancelledError:
            await self.shutdown()
            raise
        except Exception:
            self._state = EngineState.FAILED
            if self._thread.ident is not None:
                await asyncio.to_thread(self._thread.join)
            raise

    async def __aenter__(self) -> EngineLoop[Req, Res]:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.shutdown()

    def submit(self, request: Req, req_id: str) -> ClientRequestState:
        """注册消费者并非阻塞提交。返回的状态可通过 outputs() 逐事件读取。"""
        if not self.is_running:
            raise RuntimeError("引擎未运行") from self._failure
        self._check_loop()
        if req_id in self._inflight:
            raise ValueError(f"请求 ID 正在使用: {req_id}")
        if len(self._inflight) >= self._max_requests:
            raise asyncio.QueueFull("引擎请求数已达上限")
        client = ClientRequestState(req_id, max_outputs=self._max_outputs)
        self._clients[req_id] = client
        self._inflight[req_id] = _InFlight(client)
        self._commands.put(SubmitRequest(req_id, request, self._inflight[req_id].cancelled))
        return client

    def abort(self, req_id: str) -> None:
        """提交取消命令，由消费者的终态确认取消结果。"""
        self._check_loop()
        entry = self._inflight.get(req_id)
        if self.is_running and entry is not None and not entry.cancelled.is_set():
            entry.cancelled.set()
            self._commands.put(AbortRequest(req_id))

    async def abort_and_wait(
        self, req_id: str, *, expected: ClientRequestState | None = None,
    ) -> None:
        """等待调用时对应的请求结束，避免轮询或误等复用相同 ID 的后续请求。"""
        self._check_loop()
        entry = self._inflight.get(req_id)
        if entry is not None and (expected is None or entry.client is expected):
            self.abort(req_id)
            await entry.released.wait()

    async def shutdown(self) -> None:
        """停止接入并唤醒后台线程。等待期间应用循环仍可处理最后的分发回调。"""
        if self.state is EngineState.STOPPED:
            return
        if self._loop is not None:
            self._check_loop()
        if not self._stop.is_set():
            self._state = EngineState.STOPPING
            self._stop.set()
            self._commands.put(Shutdown())
        if self._thread.ident is not None:
            await asyncio.to_thread(self._thread.join)
        self._state = EngineState.STOPPED

    def _started(self) -> None:
        if not self._ready.done():
            if self._stop.is_set():
                self._ready.cancel()
            else:
                self._state = EngineState.RUNNING
                self._ready.set_result(None)

    def _exited(self, error: Exception | None) -> None:
        """在应用线程兜底唤醒尚未准入或未收到终态的消费者。"""
        if error is not None:
            self._failure = error
            self._state = EngineState.FAILED
        if not self._ready.done():
            if error is not None:
                self._ready.set_exception(error)
            else:
                self._ready.cancel()
        status = RequestStatus.FAILED if error is not None else RequestStatus.ABORTED
        for client in self._clients.values():
            client.push(OutputMessage(client.req_id, status=status, error=error))
        self._clients.clear()
        for entry in self._inflight.values():
            entry.released.set()
        self._inflight.clear()
        while not self._commands.empty():
            self._commands.get_nowait()

    def _deliver(self, messages: list[OutputMessage], ack: Future[None]) -> None:
        """仅在应用事件循环中操作异步队列。溢出请求保留 ID 直到后台终态到达。"""
        try:
            for msg in messages:
                if msg.output is not None and msg.req_id in self._clients:
                    msg.output.elapsed_s = perf_counter() - self._clients[msg.req_id].submitted_at
            overflow = dispatch_messages(self._clients, messages)
            for msg in messages:
                if msg.is_terminal:
                    entry = self._inflight.pop(msg.req_id, None)
                    if entry is not None:
                        entry.released.set()
            for req_id in overflow:
                self.abort(req_id)
        except Exception as error:
            ack.set_exception(error)
        else:
            ack.set_result(None)

    def _publish(self, messages: list[OutputMessage]) -> None:
        """最多保留一个在途批次。只等待分发，不等待用户读取。"""
        if not messages:
            return
        assert self._loop is not None
        ack: Future[None] = Future()
        self._loop.call_soon_threadsafe(self._deliver, messages, ack)
        while not wait([ack], timeout=0.5).done:
            if self._loop.is_closed():
                raise RuntimeError("应用事件循环已关闭")
        ack.result()

    def _handle_command(
        self, command: EngineCommand[Req], active: set[str], messages: list[OutputMessage]
    ) -> None:
        if isinstance(command, Shutdown):
            return
        req_id = command.req_id
        try:
            if isinstance(command, AbortRequest):
                self._orch.abort(req_id)
            elif command.cancelled.is_set():
                messages.append(OutputMessage(req_id, status=RequestStatus.ABORTED))
            else:
                payload = self.pipeline.prepare_request(command.request, req_id)
                if command.cancelled.is_set() or self._stop.is_set():
                    messages.append(OutputMessage(req_id, status=RequestStatus.ABORTED))
                    return
                if payload.req_id != req_id:
                    raise ValueError("prepare_request 必须保留请求 ID")
                self._orch.submit(payload)
                active.add(req_id)
        except Exception as error:
            # 输入转换失败时编排器尚未注册请求，需要在此补发失败消息。
            messages.extend(self._orch.drain_messages())
            if not any(m.req_id == req_id and m.is_terminal for m in messages):
                messages.append(OutputMessage(req_id, status=RequestStatus.FAILED, error=error))
        else:
            messages.extend(self._orch.drain_messages())

    def _tick(self, active: set[str]) -> None:
        messages: list[OutputMessage] = []
        for index in range(self._commands_per_step):
            if self._stop.is_set():
                break
            try:
                command = self._commands.get(block=index == 0 and not active)
            except Empty:
                break
            self._handle_command(command, active, messages)
        if not self._stop.is_set() and self._orch.has_pending():
            try:
                self._orch.step()
            except Exception:
                failed = self._orch.drain_messages()
                if not any(m.status is RequestStatus.FAILED for m in failed):
                    raise
                messages.extend(failed)
            else:
                messages.extend(self._orch.drain_messages())
        active.difference_update(m.req_id for m in messages if m.is_terminal)
        if active and not self._stop.is_set() and not self._orch.has_pending():
            raise RuntimeError("编排器仍有未结束请求但没有可执行任务")
        self._publish(messages)

    def _run(self) -> None:
        """推理线程独占请求转换、提交、调度和清理。"""
        assert self._loop is not None
        error = None
        active: set[str] = set()
        try:
            with torch.inference_mode(), self._orch.capture_messages():
                if self._orch.has_pending():
                    raise RuntimeError("编排器已有任务")
                self._loop.call_soon_threadsafe(self._started)
                try:
                    while not self._stop.is_set():
                        self._tick(active)
                except Exception as exc:
                    error = exc
                finally:
                    for req_id in active:
                        try:
                            self._orch.abort(req_id)
                        except Exception as exc:
                            if error is None:
                                error = exc
                    # 致命异常统一由应用端发送 FAILED，不能把清理动作误报为用户取消。
                    if error is None:
                        self._publish(self._orch.drain_messages())
        except Exception as exc:
            error = exc
        finally:
            if error is None and not self._stop.is_set():
                error = RuntimeError("后台推理线程意外退出")
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._exited, error)
