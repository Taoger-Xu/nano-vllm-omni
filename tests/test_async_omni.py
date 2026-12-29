"""通过真实后台线程验证异步入口、独立流、取消与结果聚合。"""

import asyncio
from contextlib import aclosing
from threading import Event, get_ident

import pytest

from nano_vllm_omni import (
    AsyncOmni, BaseStage, GenStage, OmniRequestOutputs, Orchestrator, PipelineConfig,
    StageConfig, StageExecutionType, StageOutput, StagePayload,
)


class ByteStage(BaseStage):
    """每步生成一个字节。负数表示等待取消，用于稳定复现提前退出。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pending = {}
        self.started = Event()
        self.aborted = []

    def add_request(self, payload):
        self.pending[payload.req_id] = iter(payload.token_ids)
        self.started.set()

    def step(self):
        outputs = []
        for key, tokens in list(self.pending.items()):
            token = next(tokens, -1)
            if token < 0:
                continue
            done = token == 0
            if done:
                del self.pending[key]
            payload = StagePayload(key, 0, token_ids=[] if done else [token])
            outputs.append(StageOutput(key, 0, payload, done))
        return outputs

    def has_pending(self):
        return bool(self.pending)

    def abort(self, req_id):
        self.aborted.append(req_id)
        self.pending.pop(req_id, None)


class BytePipeline:
    """用跨事件的 UTF-8 字节验证流式解码器互相独立。"""

    def __init__(self, visible=True):
        cfg = StageConfig(0, "byte", StageExecutionType.AR, final_output=visible, final_output_type="text")
        self.stage = ByteStage(cfg)
        self.orchestrator = Orchestrator(PipelineConfig("", "test", (cfg,), device="cpu"), {0: self.stage})
        self.decoders = 0

    def prepare_request(self, request, req_id):
        if request == "错误":
            raise ValueError("输入错误")
        tokens = list(request.encode())
        if not request.endswith("!"):
            tokens.append(0)
        return StagePayload(req_id, 0, token_ids=tokens)

    def create_text_decoder(self):
        import codecs
        self.decoders += 1
        decoder = codecs.getincrementaldecoder("utf-8")()
        return lambda ids, done: decoder.decode(bytes(ids), final=done)

    def build_result(self, outputs):
        assert isinstance(outputs, OmniRequestOutputs)
        assert all(out.text is None and out.req_id == outputs.req_id for out in outputs)
        assert outputs.total_s > 0
        return outputs.req_id, bytes(t for out in outputs for t in out.token_ids).decode()


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 5))


async def collect(stream):
    return "".join([event.text async for event in stream])


def test_concurrent_stream_and_generate():
    async def scenario():
        pipeline = BytePipeline()
        async with AsyncOmni(pipeline) as omni:
            assert omni.is_running
            a, b, c, d = await asyncio.gather(
                collect(omni.stream("杭州")), collect(omni.stream("上海")),
                omni.generate("北京"), omni.generate("广州"),
            )
            assert (a, b, c[1], d[1]) == ("杭州", "上海", "北京", "广州")
            assert c[0] != d[0] and pipeline.decoders == 2
        assert not omni.is_running

    run(scenario())


def test_manual_lifecycle_empty_output():
    async def scenario():
        pipe = BytePipeline(visible=False)
        omni = AsyncOmni(pipe)
        with pytest.raises(RuntimeError):
            await omni.generate("a")
        await omni.start()
        assert await omni.generate("a", req_id="silent") == ("silent", "")
        await omni.shutdown()
        await omni.shutdown()
        with pytest.raises(RuntimeError):
            await omni.start()

    run(scenario())


def test_explicit_abort_and_duplicate_id():
    async def scenario():
        pipe = BytePipeline()
        async with AsyncOmni(pipe) as omni:
            task = asyncio.create_task(omni.generate("!", req_id="a"))
            assert await asyncio.to_thread(pipe.stage.started.wait, 2)
            with pytest.raises(ValueError, match="正在使用"):
                await omni.generate("重复", req_id="a")
            assert await omni.generate("正常", req_id="b") == ("b", "正常")
            await asyncio.gather(omni.abort("a"), omni.abort("a"))
            assert pipe.stage.aborted == ["a"]
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await omni.generate("复用", req_id="a") == ("a", "复用")
            await omni.abort("unknown")

    run(scenario())


def test_task_cancellation_and_explicit_stream_close():
    async def scenario():
        pipe = BytePipeline()
        async with AsyncOmni(pipe) as omni:
            task = asyncio.create_task(omni.generate("!", req_id="cancel"))
            assert await asyncio.to_thread(pipe.stage.started.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            stream = omni.stream("abc!", req_id="close")
            assert pipe.stage.aborted == ["cancel"]
            async with aclosing(stream):
                assert (await anext(stream)).text == "a"
            assert pipe.stage.aborted == ["cancel", "close"]
            assert await omni.generate("继续", req_id="close") == ("close", "继续")

    run(scenario())


def test_old_stream_close_cannot_abort_reused_id():
    async def scenario():
        pipe = BytePipeline()
        async with AsyncOmni(pipe) as omni:
            old = omni.stream("", req_id="same")
            assert (await anext(old)).finished
            new = omni.stream("x!", req_id="same")
            assert (await anext(new)).text == "x"
            await old.aclose()
            assert not pipe.stage.aborted
            await new.aclose()
            assert pipe.stage.aborted == ["same"]

    run(scenario())


def test_input_and_decode_errors_release_request(monkeypatch):
    async def scenario():
        pipe = BytePipeline()
        async with AsyncOmni(pipe) as omni:
            with pytest.raises(ValueError, match="输入错误"):
                await omni.generate("错误", req_id="a")

            def decode(ids, done):
                raise ValueError("解码错误")

            monkeypatch.setattr(pipe, "create_text_decoder", lambda: decode)
            with pytest.raises(ValueError, match="解码错误"):
                await anext(omni.stream("!", req_id="a"))
            assert pipe.stage.aborted == ["a"]
            assert await omni.generate("正常", req_id="a") == ("a", "正常")

    run(scenario())


def test_aggregation_does_not_block_event_loop(monkeypatch):
    async def scenario():
        pipe = BytePipeline()
        owner = get_ident()
        build = pipe.build_result

        def aggregate(outputs):
            assert get_ident() != owner
            return build(outputs)

        monkeypatch.setattr(pipe, "build_result", aggregate)
        async with AsyncOmni(pipe) as omni:
            assert await omni.generate("a", "id") == ("id", "a")

    run(scenario())


def test_shutdown_wakes_active_generation():
    async def scenario():
        pipe = BytePipeline()
        async with AsyncOmni(pipe) as omni:
            task = asyncio.create_task(omni.generate("!", "a"))
            assert await asyncio.to_thread(pipe.stage.started.wait, 2)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not pipe.orchestrator.has_pending()

    run(scenario())


def test_text_stage_end_does_not_end_audio_request():
    class TwoStages:
        def __init__(self):
            text = StageConfig(0, "text", StageExecutionType.GENERATION,
                               final_output=True, final_output_type="text")
            audio = StageConfig(1, "audio", StageExecutionType.GENERATION, input_sources=(0,),
                                final_output=True, final_output_type="audio")
            self.orchestrator = Orchestrator(
                PipelineConfig("", "test", (text, audio), device="cpu"),
                {s.stage_id: GenStage(s, lambda batch: batch) for s in (text, audio)},
            )

        def prepare_request(self, request, req_id):
            return StagePayload(req_id, 0, token_ids=[request])

        def build_result(self, outputs):
            return [out.modality for out in outputs]

    async def scenario():
        async with AsyncOmni(TwoStages()) as omni:
            outputs = [out async for out in omni.stream(1)]
            assert [out.modality for out in outputs] == ["text", "audio"]
            assert all(out.finished and out.text is None for out in outputs)
            assert await omni.generate(1) == ["text", "audio"]

    run(scenario())


def test_slow_stream_and_capacity_limits():
    async def scenario():
        async with AsyncOmni(BytePipeline(), max_outputs=1, max_requests=2) as omni:
            stream = omni.stream("abcdef!", "slow")
            assert (await anext(stream)).text == "a"
            assert await omni.generate("x", "fast") == ("fast", "x")
            with pytest.raises(asyncio.QueueFull):
                await collect(stream)

    run(scenario())


def test_abort_waits_for_overflow_cleanup(monkeypatch):
    """消费者先收到溢出通知，后台释放请求后才允许取消等待者返回。"""
    async def scenario():
        pipe = BytePipeline()
        entered, resume = Event(), Event()
        abort = pipe.stage.abort

        def blocked_abort(req_id):
            entered.set()
            assert resume.wait(2)
            abort(req_id)

        monkeypatch.setattr(pipe.stage, "abort", blocked_abort)
        async with AsyncOmni(pipe, max_outputs=1, max_requests=1) as omni:
            stream = omni.stream("abcdef!", "slow")
            await anext(stream)
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                stops = [asyncio.create_task(omni.abort("slow")) for _ in range(3)]
                await asyncio.sleep(0)
                assert all(not task.done() for task in stops)
                stops[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await stops[0]
            finally:
                resume.set()
            await asyncio.gather(*stops[1:])
            assert pipe.stage.aborted == ["slow"]
            assert await omni.generate("x", "slow") == ("slow", "x")
            with pytest.raises(asyncio.QueueFull):
                await collect(stream)

    run(scenario())


def test_mixed_requests_recover_capacity(monkeypatch):
    async def scenario():
        pipe = BytePipeline()
        build = pipe.build_result

        def aggregate(outputs):
            if outputs.req_id == "bad-result":
                raise ValueError("聚合失败")
            return build(outputs)

        monkeypatch.setattr(pipe, "build_result", aggregate)
        async with AsyncOmni(pipe, max_requests=8, commands_per_step=1) as omni:
            for _ in range(5):
                tasks = [asyncio.create_task(omni.generate("!", str(i))) for i in range(4)]
                await asyncio.sleep(0)
                tasks[0].cancel()
                results = await asyncio.gather(
                    *tasks, omni.generate("错误", "bad-input"), omni.generate("a", "bad-result"),
                    collect(omni.stream("杭州", "stream")), omni.generate("北京", "ok"),
                    *(omni.abort(str(i)) for i in range(1, 4)), return_exceptions=True,
                )
                assert all(isinstance(r, asyncio.CancelledError) for r in results[:4])
                assert [str(r) for r in results[4:6]] == ["输入错误", "聚合失败"]
                assert results[6:] == ["杭州", ("ok", "北京"), None, None, None]
        assert not pipe.orchestrator.has_pending()

    run(scenario())
