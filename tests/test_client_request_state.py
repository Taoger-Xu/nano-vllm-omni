"""用户侧队列、终态消息和同步编排器之间的 CPU 闭环。"""

import asyncio

import pytest

from nano_vllm_omni import (
    ClientRequestState, GenStage, OmniOutput, Orchestrator, OutputMessage,
    PipelineConfig, RequestStatus, StageConfig, StageExecutionType, StagePayload,
)
from nano_vllm_omni.entrypoints import dispatch_messages


def data(req_id, text, finished=False):
    return OutputMessage(req_id, output=OmniOutput(req_id, "text", text=text, finished=finished))


async def collect(state):
    return [out.text async for out in state.outputs()]


def test_interleaved_requests_and_stage_completion():
    async def run():
        a, b = ClientRequestState("a"), ClientRequestState("b")
        requests = {"a": a, "b": b}
        readers = [asyncio.create_task(collect(s)) for s in (a, b)]
        await asyncio.sleep(0)
        assert dispatch_messages(requests, [
            data("a", "杭", True), data("b", "北京"),
            OutputMessage("b", status=RequestStatus.FINISHED),
        ]) == []
        assert await readers[1] == ["北京"]
        assert not readers[0].done() and a.status is None
        assert requests == {"a": a}
        dispatch_messages(requests, [
            data("a", "州"), OutputMessage("a", status=RequestStatus.FINISHED),
            data("a", "迟到"), OutputMessage("a", status=RequestStatus.ABORTED),
        ])
        assert await readers[0] == ["杭", "州"]
        assert a.status is RequestStatus.FINISHED and not requests
        assert await collect(a) == []

    asyncio.run(asyncio.wait_for(run(), 2))


def test_overflow_does_not_block_another_consumer():
    async def run():
        a, b = (ClientRequestState(k, max_outputs=1) for k in "ab")
        requests = {"a": a, "b": b}
        overflow = dispatch_messages(requests, [
            data("a", "首块"), data("a", "超限"), data("a", "忽略"),
            data("b", "正常"), OutputMessage("b", status=RequestStatus.FINISHED),
        ])
        assert overflow == ["a"] and not requests
        assert await collect(b) == ["正常"]
        assert a.status is RequestStatus.FAILED
        stream = a.outputs()
        assert (await anext(stream)).text == "首块"
        with pytest.raises(asyncio.QueueFull):
            await anext(stream)

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("status", [RequestStatus.FINISHED, RequestStatus.ABORTED, RequestStatus.FAILED])
def test_terminal_wakes_waiter_once(status):
    async def run():
        state = ClientRequestState("a")
        task = asyncio.create_task(collect(state))
        await asyncio.sleep(0)
        error = ValueError("计算异常") if status is RequestStatus.FAILED else None
        state.push(OutputMessage("a", status=status, error=error))
        state.push(OutputMessage("a", status=RequestStatus.FINISHED))
        assert state.status is status
        if error:
            with pytest.raises(ValueError) as exc:
                await task
            assert exc.value is error
        elif status is RequestStatus.ABORTED:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == []
        assert await collect(state) == []

    asyncio.run(asyncio.wait_for(run(), 2))


def test_single_reader_and_cancelled_wait():
    async def run():
        state = ClientRequestState("a")
        with pytest.raises(ValueError):
            state.push(data("b", "错误"))
        task = asyncio.create_task(collect(state))
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="消费者"):
            await collect(state)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        state.push(data("a", "继续"))
        state.push(OutputMessage("a", status=RequestStatus.FINISHED))
        assert await collect(state) == ["继续"]

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("capacity", [0, -1, 0.5, True])
def test_capacity_must_be_bounded(capacity):
    with pytest.raises(ValueError):
        ClientRequestState("a", max_outputs=capacity)


def test_wrong_loop_rejected():
    async def create():
        return ClientRequestState("a")

    state = asyncio.run(create())
    with pytest.raises(RuntimeError, match="事件循环"):
        asyncio.run(collect(state))


def test_orchestrator_messages_reach_independent_consumers():
    async def run():
        cfg = StageConfig(0, "echo", StageExecutionType.GENERATION, max_num_seqs=1,
                          final_output=True, final_output_type="text")
        orch = Orchestrator(PipelineConfig("", "echo", (cfg,), device="cpu"),
                            {0: GenStage(cfg, lambda batch: batch)})
        a, b = ClientRequestState("a"), ClientRequestState("b")
        requests = {"a": a, "b": b}
        with orch.capture_messages():
            for key in requests:
                orch.submit(StagePayload(key, 0, token_ids=[ord(key)]))
            orch.step()
            dispatch_messages(requests, orch.drain_messages())
            assert [o.token_ids async for o in a.outputs()] == [[ord("a")]]
            assert orch.has_pending() and requests == {"b": b}
            orch.abort("b")
            dispatch_messages(requests, orch.drain_messages())
            with pytest.raises(asyncio.CancelledError):
                await collect(b)
        assert not requests and not orch.has_pending()

    asyncio.run(asyncio.wait_for(run(), 2))
