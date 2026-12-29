"""后台推理线程、事件循环与真实编排器之间的 CPU 闭环。"""

import asyncio
from threading import Event, get_ident

import pytest
import torch

from nano_vllm_omni import (
    BaseStage, EngineLoop, EngineState, Omni, Orchestrator, PipelineConfig,
    RequestStatus, StageConfig, StageExecutionType, StageOutput, StagePayload,
)


class CountingStage(BaseStage):
    """每轮为每条请求输出一个数字，可在第一轮暂停计算。"""

    def __init__(self, config):
        super().__init__(config)
        self.pending = {}
        self.steps = []
        self.aborted = []
        self.entered = Event()
        self.resume = Event()
        self.resume.set()

    def add_request(self, payload):
        self.pending[payload.req_id] = list(payload.token_ids)

    def has_pending(self):
        return bool(self.pending)

    def abort(self, req_id):
        self.pending.pop(req_id, None)
        self.aborted.append(req_id)

    def step(self):
        assert torch.is_inference_mode_enabled()
        self.steps.append(set(self.pending))
        self.entered.set()
        assert self.resume.wait(3)
        outputs = []
        for key in list(self.pending):
            if key == "bad-step":
                self.failed_req_id = key
                raise ValueError("单请求失败")
            tokens = self.pending[key]
            payload = StagePayload(key, 0, token_ids=[tokens.pop(0)])
            outputs.append(StageOutput(key, 0, payload, not tokens))
            if not tokens:
                del self.pending[key]
        return outputs


class CountingPipeline:
    """将生成长度转换为数字序列，记录输入处理所在的线程。"""

    def __init__(self):
        cfg = StageConfig(0, "count", StageExecutionType.AR, final_output=True, final_output_type="text")
        self.stage = CountingStage(cfg)
        self.orchestrator = Orchestrator(PipelineConfig("", "cpu", (cfg,), device="cpu"), {0: self.stage})
        self.threads = []

    def prepare_request(self, request, req_id):
        self.threads.append(get_ident())
        if request < 1:
            raise ValueError("无效长度")
        return StagePayload(req_id, 0, token_ids=list(range(request)))

    def build_result(self, outputs):
        return [o.token_ids[0] for o in outputs]


async def read(client):
    result = []
    async for out in client.outputs():
        assert out.elapsed_s is not None
        result.extend(out.token_ids)
    return result


def run(coro):
    asyncio.run(asyncio.wait_for(coro, timeout=6))


def test_dynamic_admission_and_independent_progress():
    async def scenario():
        pipe = CountingPipeline()
        stage = pipe.stage
        stage.resume.clear()
        async with EngineLoop(pipe) as engine:
            a = engine.submit(4, "a")
            try:
                assert await asyncio.to_thread(stage.entered.wait, 2)
                b = engine.submit(1, "b")
                with pytest.raises(RuntimeError, match="独占"):
                    Omni(pipe).generate(1)
                with pytest.raises(ValueError):
                    engine.submit(2, "a")
            finally:
                stage.resume.set()
            assert await read(b) == [0]
            assert await read(a) == list(range(4))
            assert stage.steps == [{"a"}, {"a", "b"}, {"a"}, {"a"}]
            assert set(pipe.threads) == {engine._thread.ident}
            assert get_ident() not in pipe.threads
            assert await read(engine.submit(1, "a")) == [0]
        assert not engine._thread.is_alive()
        assert not pipe.orchestrator.has_pending()

    run(scenario())


def test_idle_and_lifecycle():
    async def scenario():
        pipe = CountingPipeline()
        engine = EngineLoop(pipe)
        assert engine.state is EngineState.CREATED
        with pytest.raises(RuntimeError):
            engine.submit(1, "a")
        await engine.start()
        assert engine.is_running
        with pytest.raises(RuntimeError):
            await engine.start()
        with pytest.raises(RuntimeError, match="消费者"):
            await EngineLoop(pipe).start()
        assert not pipe.stage.steps
        await asyncio.gather(engine.shutdown(), engine.shutdown())
        await engine.shutdown()
        assert engine.state is EngineState.STOPPED and not engine._thread.is_alive()
        with pytest.raises(RuntimeError):
            await engine.start()
        assert not pipe.stage.steps

    run(scenario())


def test_cancel_waiting_and_running():
    async def scenario():
        pipe = CountingPipeline()
        pipe.stage.resume.clear()
        async with EngineLoop(pipe) as engine:
            a = engine.submit(5, "a")
            try:
                assert await asyncio.to_thread(pipe.stage.entered.wait, 2)
                b = engine.submit(1, "b")
                c = engine.submit(2, "c")
                engine.abort("a")
                engine.abort("a")
                engine.abort("b")
            finally:
                pipe.stage.resume.set()
            for client in (a, b):
                with pytest.raises(asyncio.CancelledError):
                    await read(client)
            assert await read(c) == [0, 1]
            assert pipe.stage.aborted == ["a"]
            assert len(pipe.threads) == 2
            assert all("b" not in step for step in pipe.stage.steps)

    run(scenario())


def test_bad_input_and_local_stage_failure():
    async def scenario():
        async with EngineLoop(CountingPipeline()) as engine:
            bad = engine.submit(-1, "bad-input")
            fail = engine.submit(1, "bad-step")
            ok = engine.submit(2, "ok")
            with pytest.raises(ValueError, match="无效长度"):
                await read(bad)
            with pytest.raises(ValueError, match="单请求失败"):
                await read(fail)
            assert await read(ok) == [0, 1]
            assert engine.is_running

    run(scenario())


def test_queue_overflow_cancels_only_slow_client():
    async def scenario():
        pipe = CountingPipeline()
        async with EngineLoop(pipe, max_outputs=1) as engine:
            slow = engine.submit(100, "slow")
            fast = engine.submit(5, "fast")
            assert await read(fast) == list(range(5))
            with pytest.raises(asyncio.QueueFull):
                await read(slow)
            assert pipe.stage.aborted == ["slow"]
            assert await read(engine.submit(1, "slow")) == [0]

    run(scenario())


def test_shutdown_in_flight_and_queued():
    async def scenario():
        pipe = CountingPipeline()
        pipe.stage.resume.clear()
        engine = EngineLoop(pipe, max_requests=2)
        await engine.start()
        a = engine.submit(10, "a")
        try:
            assert await asyncio.to_thread(pipe.stage.entered.wait, 2)
            b = engine.submit(1, "b")
            with pytest.raises(asyncio.QueueFull):
                engine.submit(1, "c")
            stop = asyncio.create_task(engine.shutdown())
            await asyncio.sleep(0)
            assert engine.state is EngineState.STOPPING
            with pytest.raises(RuntimeError):
                engine.submit(1, "d")
        finally:
            pipe.stage.resume.set()
        await stop
        for client in (a, b):
            with pytest.raises(asyncio.CancelledError):
                await read(client)
        assert not pipe.stage.pending and not engine._thread.is_alive()
        assert len(pipe.threads) == 1

    run(scenario())


def test_fatal_engine_error_wakes_all(monkeypatch):
    async def scenario():
        pipe = CountingPipeline()

        def fail():
            raise RuntimeError("引擎故障")

        monkeypatch.setattr(pipe.orchestrator, "step", fail)
        engine = EngineLoop(pipe)
        await engine.start()
        clients = [engine.submit(3, key) for key in ("a", "b")]
        for client in clients:
            with pytest.raises(RuntimeError, match="引擎故障"):
                await read(client)
            assert client.status is RequestStatus.FAILED
        assert engine.state is EngineState.FAILED
        await engine.shutdown()
        assert not engine._thread.is_alive() and not pipe.stage.pending

    run(scenario())


def test_cancel_before_admission_with_one_command_per_step():
    async def scenario():
        pipe = CountingPipeline()
        pipe.stage.resume.clear()
        async with EngineLoop(pipe, commands_per_step=1) as engine:
            a = engine.submit(2, "a")
            try:
                assert await asyncio.to_thread(pipe.stage.entered.wait, 2)
                b = engine.submit(1, "b")
                engine.abort("b")
            finally:
                pipe.stage.resume.set()
            with pytest.raises(asyncio.CancelledError):
                await read(b)
            assert await read(a) == [0, 1]
            assert len(pipe.threads) == 1
            assert await read(engine.submit(1, "b")) == [0]

    run(scenario())


def test_cancel_during_prepare(monkeypatch):
    async def scenario():
        pipe = CountingPipeline()
        started, resume = Event(), Event()
        prepare = pipe.prepare_request

        def blocked(request, req_id):
            started.set()
            assert resume.wait(3)
            return prepare(request, req_id)

        monkeypatch.setattr(pipe, "prepare_request", blocked)
        async with EngineLoop(pipe, commands_per_step=1) as engine:
            a = engine.submit(1, "a")
            try:
                assert await asyncio.to_thread(started.wait, 2)
                engine.abort("a")
            finally:
                resume.set()
            with pytest.raises(asyncio.CancelledError):
                await read(a)
            assert not pipe.stage.steps

    run(scenario())


def test_busy_pipeline_rejected_without_aborting_owner():
    async def scenario():
        pipe = CountingPipeline()
        orch = pipe.orchestrator
        orch.submit(StagePayload("existing", 0, token_ids=[1]))
        engine = EngineLoop(pipe)
        with pytest.raises(RuntimeError, match="已有任务"):
            await engine.start()
        assert engine.state is EngineState.FAILED
        assert orch.has_pending()
        orch.abort("existing")
        await engine.shutdown()

    run(scenario())


def test_no_consumer_still_finishes_and_releases_engine():
    async def scenario():
        pipe = CountingPipeline()
        async with EngineLoop(pipe) as engine:
            first = engine.submit(2, "a")
            while first.status is None:
                await asyncio.sleep(0.001)
            assert first.status is RequestStatus.FINISHED
            assert await read(engine.submit(1, "b")) == [0]
        assert await read(first) == [0, 1]
        assert not engine._thread.is_alive()

    run(scenario())


def test_driver_limits_commands_per_step():
    async def scenario():
        pipe = CountingPipeline()
        pipe.stage.resume.clear()
        async with EngineLoop(pipe, commands_per_step=1) as engine:
            a = engine.submit(3, "a")
            try:
                assert await asyncio.to_thread(pipe.stage.entered.wait, 2)
                b = engine.submit(2, "b")
                c = engine.submit(1, "c")
            finally:
                pipe.stage.resume.set()
            assert await asyncio.gather(read(a), read(b), read(c)) == [[0, 1, 2], [0, 1], [0]]
            assert pipe.stage.steps == [{"a"}, {"a", "b"}, {"a", "b", "c"}]

    run(scenario())
