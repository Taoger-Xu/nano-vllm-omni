"""用户侧请求状态与有界输出队列。所有操作都在应用事件循环中执行。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from time import perf_counter

from nano_vllm_omni.payload import OmniOutput
from nano_vllm_omni.request import OutputMessage, RequestStatus


class ClientRequestState:
    """一条请求对应一个消费者，数据队列额外预留一个终态位置。"""

    def __init__(self, req_id: str, *, max_outputs: int = 64) -> None:
        if type(max_outputs) is not int or max_outputs <= 0:
            raise ValueError("max_outputs 必须为正整数")
        self.req_id = req_id
        self.submitted_at = perf_counter()
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[OutputMessage] = asyncio.Queue(maxsize=max_outputs + 1)
        self._terminal = asyncio.Event()
        self._reading = False
        self._exhausted = False
        self._status: RequestStatus | None = None

    @property
    def status(self) -> RequestStatus | None:
        """尚未收到终态时返回 None，阶段结束不改变此状态。"""
        return self._status

    def _check_loop(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("请在创建请求的事件循环中操作输出队列")

    def push(self, message: OutputMessage) -> None:
        """非阻塞投递。溢出时通知消费者失败，并向分发方报告需要取消计算。"""
        self._check_loop()
        if message.req_id != self.req_id:
            raise ValueError("消息与客户端请求 ID 不一致")
        if self._status is not None:
            return
        if not message.is_terminal and self._queue.qsize() >= self._queue.maxsize - 1:
            self._status = RequestStatus.FAILED
            self._terminal.set()
            error = asyncio.QueueFull(f"请求 {self.req_id} 的输出队列已满")
            self._queue.put_nowait(OutputMessage(self.req_id, status=self._status, error=error))
            raise asyncio.QueueFull(self.req_id)
        self._queue.put_nowait(message)
        self._status = message.status
        if message.is_terminal:
            self._terminal.set()

    async def wait_terminal(self) -> None:
        """等待终态交付，不与输出迭代器竞争队列中的事件。"""
        self._check_loop()
        await self._terminal.wait()

    async def outputs(self) -> AsyncIterator[OmniOutput]:
        """按顺序读出数据，正常结束时停止，取消或失败时唤醒并抛出对应异常。"""
        self._check_loop()
        if self._reading:
            raise RuntimeError("同一请求只允许一个消费者")
        self._reading = True
        try:
            while not self._exhausted:
                message = await self._queue.get()
                self._queue.task_done()
                if message.output is not None:
                    yield message.output
                    continue
                self._exhausted = True
                if message.status is RequestStatus.ABORTED:
                    raise asyncio.CancelledError(self.req_id)
                if message.error is not None:
                    raise message.error
        finally:
            self._reading = False


def dispatch_messages(
    requests: dict[str, ClientRequestState], messages: Iterable[OutputMessage]
) -> list[str]:
    """按 ID 分发本轮消息，移除终态请求，返回需由推理线程取消的溢出请求 ID。"""
    overflow = []
    for message in messages:
        state = requests.get(message.req_id)
        if state is None:
            continue
        try:
            state.push(message)
        except asyncio.QueueFull:
            overflow.append(message.req_id)
        if state.status is not None:
            del requests[message.req_id]
    return overflow
