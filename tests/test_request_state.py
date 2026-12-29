"""多阶段请求的独立完成、分块传输、取消和失败回滚。"""

import pytest

from nano_vllm_omni import (
    GenStage, Orchestrator, OrchestratorRequestState, PipelineConfig,
    OmniOutput, OutputMessage, RequestStatus, StageConfig, StageExecutionType,
    StageOutput, StagePayload, TokenChunkRampProcessor,
)


def pipeline(*, two_entries=False, chunks=False):
    """两个 CPU 透传阶段，第二阶段每次只消费一个分块。"""
    a = StageConfig(0, "source", StageExecutionType.GENERATION,
                    final_output=True, final_output_type="text")
    b = StageConfig(1, "target", StageExecutionType.GENERATION,
                    input_sources=() if two_entries else (0,), max_num_seqs=1,
                    final_output=True, final_output_type="audio")
    cfg = PipelineConfig("", "test", (a, b), async_chunk=chunks, device="cpu")
    processors = {(0, 1): TokenChunkRampProcessor(1, (1,))} if chunks else {}
    stages = {s.stage_id: GenStage(s, lambda batch: batch) for s in cfg.stages}
    return Orchestrator(cfg, stages, processors)


def submit(orch, req_id="A", tokens=(1,)):
    assert orch.submit(StagePayload(req_id, 0, token_ids=list(tokens))) == req_id
    state = orch.get_request_state(req_id)
    assert state is not None and state.status is RequestStatus.RUNNING
    return state


def test_visible_outputs_and_resource_completion_are_distinct():
    state = OrchestratorRequestState("A", frozenset({0, 1}), frozenset({0}))
    assert state.status is RequestStatus.WAITING
    state.status = RequestStatus.RUNNING
    state.finished_stage_ids.add(0)
    assert state.outputs_finished and not state.can_finish
    state.finished_stage_ids.add(1)
    state.pending_transfers = 1
    assert not state.can_finish
    state.pending_transfers = 0
    assert state.can_finish


def test_independent_completion_and_inflight_payloads():
    orch = pipeline()
    a, b = submit(orch), submit(orch, "B")
    assert a.active_stage_ids == {0}
    assert a.final_output_stage_ids == {0, 1}
    assert [o.modality for o in orch.step()] == ["text", "text"]
    assert not a.active_stage_ids and a.pending_transfers == 1
    assert a.finished_final_output_stage_ids == {0} and not a.outputs_finished
    assert not a.is_terminal
    assert [o.req_id for o in orch.step()] == ["A"]
    assert a.status is RequestStatus.FINISHED and a.outputs_finished
    assert orch.get_request_state("A") is None
    assert b.active_stage_ids == {1} and orch.has_pending()
    assert [o.req_id for o in orch.run_until_complete()] == ["B"]
    assert b.status is RequestStatus.FINISHED
    assert not orch.has_pending()


def test_multiple_chunks_one_stage_admission(monkeypatch):
    orch = pipeline(chunks=True)
    state = submit(orch, tokens=(1, 2, 3))
    calls = []
    stage = orch.stages[1]
    for name in ("add_request", "update_request"):
        fn = getattr(stage, name)

        def record(payload, fn=fn):
            calls.append(fn.__name__)
            fn(payload)

        monkeypatch.setattr(stage, name, record)
    orch.step()
    assert state.pending_transfers == 3
    assert not orch.step()[0].finished
    assert calls == ["add_request", "update_request", "update_request"]
    assert state.pending_transfers == 0 and state.active_stage_ids == {1}
    assert [o.finished for o in orch.run_until_complete()] == [False, True]
    assert state.status is RequestStatus.FINISHED


def test_cancel_is_idempotent_and_id_can_be_reused():
    orch = pipeline()
    a, b = submit(orch), submit(orch, "B")
    with pytest.raises(ValueError, match="重复"):
        submit(orch)
    orch.step()
    orch.abort("A")
    orch.abort("A")
    assert a.status is RequestStatus.ABORTED
    assert not a.active_stage_ids and not a.pending_transfers
    assert orch.get_request_state("A") is None
    assert [o.req_id for o in orch.run_until_complete()] == ["B"]
    assert b.status is RequestStatus.FINISHED
    new = submit(orch)
    list(orch.run_until_complete())
    orch.abort("A")
    assert new.status is RequestStatus.FINISHED and a.status is RequestStatus.ABORTED


def test_partial_submission_failure_rolls_back_only_new_request(monkeypatch):
    orch = pipeline(two_entries=True)
    a = submit(orch)
    assert a.active_stage_ids == {0, 1}
    observed = []

    def fail(payload):
        observed.append(orch.get_request_state(payload.req_id))
        raise ValueError("准入失败")

    monkeypatch.setattr(orch.stages[1], "add_request", fail)
    with pytest.raises(ValueError, match="准入失败"):
        submit(orch, "B")
    assert observed[0].status is RequestStatus.FAILED
    assert orch.get_request_state("B") is None
    assert [o.req_id for o in orch.run_until_complete()] == ["A", "A"]
    assert a.status is RequestStatus.FINISHED


def test_step_failure_cleans_shared_batch(monkeypatch):
    orch = pipeline()
    a, b = submit(orch), submit(orch, "B")

    def fail(batch):
        raise RuntimeError("批量计算异常")

    monkeypatch.setattr(orch.stages[1], "decode_fn", fail)
    orch.step()
    with pytest.raises(RuntimeError, match="批量计算异常"):
        orch.step()
    for state in (a, b):
        assert state.status is RequestStatus.FAILED
        assert not state.active_stage_ids and not state.pending_transfers
        assert orch.get_request_state(state.req_id) is None
    assert not orch.has_pending()


def test_missing_downstream_input_fails_explicitly(monkeypatch):
    orch = pipeline()
    state = submit(orch)
    monkeypatch.setattr(orch.processors[0, 1], "process", lambda *args, **kwargs: [])
    with pytest.raises(RuntimeError, match="缺少必要阶段"):
        orch.step()
    assert state.status is RequestStatus.FAILED
    assert not orch.has_pending()


def test_isolated_stage_error_preserves_waiting_request(monkeypatch):
    orch = pipeline()
    a, b = submit(orch), submit(orch, "B")
    orch.step()
    stage = orch.stages[1]

    def fail_first(batch):
        stage.failed_req_id = batch[0].req_id
        raise ValueError("单条请求失败")

    with monkeypatch.context() as patch:
        patch.setattr(stage, "decode_fn", fail_first)
        with pytest.raises(ValueError, match="单条请求失败"):
            orch.step()
    assert a.status is RequestStatus.FAILED
    assert b.status is RequestStatus.RUNNING
    assert [o.req_id for o in orch.run_until_complete()] == ["B"]
    assert b.status is RequestStatus.FINISHED


def test_early_downstream_finish_does_not_restart(monkeypatch):
    """模拟下游先达到生成长度上限，后续上游输入不能重新启动下游。"""
    orch = pipeline(chunks=True)
    state = submit(orch)
    source = orch.stages[0]
    # 保留源阶段队列中的末块，先模拟一个中间结果。
    with monkeypatch.context() as patch:
        patch.setattr(source, "step", lambda: [
            StageOutput("A", 0, StagePayload("A", 0, token_ids=[1], is_finished=False), False)
        ])
        orch.step()
    # 下游只需要首块，模拟达到生成上限后立即完成。
    target = orch.stages[1]
    add = target.add_request

    def accept_first(payload):
        payload.is_finished = True
        add(payload)

    monkeypatch.setattr(target, "add_request", accept_first)
    assert [o.modality for o in orch.step()] == ["audio", "text"]
    assert state.status is RequestStatus.FINISHED
    assert not orch.has_pending()


@pytest.mark.parametrize("fields", [
    {},
    {"status": RequestStatus.WAITING},
    {"status": RequestStatus.RUNNING},
    {"status": RequestStatus.FAILED},
    {"status": RequestStatus.FINISHED, "error": ValueError()},
    {"status": RequestStatus.ABORTED, "error": ValueError()},
    {"output": OmniOutput("B", "text")},
    {"output": OmniOutput("A", "text"), "status": RequestStatus.FINISHED},
    {"output": OmniOutput("A", "text"), "error": ValueError()},
])
def test_invalid_output_messages(fields):
    with pytest.raises(ValueError):
        OutputMessage("A", **fields)


def test_last_chunk_precedes_request_terminal():
    orch = pipeline(chunks=True)
    with orch.capture_messages():
        submit(orch, tokens=(1, 2, 3))
        outputs = list(orch.run_until_complete())
        messages = orch.drain_messages()
        assert [m.output for m in messages[:-1]] == outputs
        assert [m.output.modality for m in messages[:-1]] == ["text", "audio", "audio", "audio"]
        assert messages[0].output.finished and not messages[0].is_terminal
        assert messages[-2].output.finished and not messages[-2].is_terminal
        assert messages[-1] == OutputMessage("A", status=RequestStatus.FINISHED)
        assert messages[-1].is_terminal
        orch.abort("A")
        assert orch.drain_messages() == []


def test_messages_independent_completion_and_id_reuse():
    orch = pipeline()
    with orch.capture_messages():
        submit(orch)
        submit(orch, "B")
        orch.step()
        assert all(not m.is_terminal for m in orch.drain_messages())
        orch.step()
        assert orch.has_pending()
        orch.abort("B")
        orch.abort("B")
        submit(orch, "B")
        list(orch.run_until_complete())
        assert [(m.req_id, m.status) for m in orch.drain_messages()] == [
            ("A", None), ("A", RequestStatus.FINISHED), ("B", RequestStatus.ABORTED),
            ("B", None), ("B", None), ("B", RequestStatus.FINISHED),
        ]


def test_completion_without_visible_output():
    config = StageConfig(0, "silent", StageExecutionType.GENERATION)
    orch = Orchestrator(PipelineConfig("", "test", (config,), device="cpu"),
                        {0: GenStage(config, lambda batch: batch)})
    with orch.capture_messages():
        submit(orch)
        assert orch.step() == []
        assert orch.drain_messages() == [OutputMessage("A", status=RequestStatus.FINISHED)]


def test_failed_submission_and_duplicate_id(monkeypatch):
    orch = pipeline(two_entries=True)
    with orch.capture_messages():
        submit(orch)
        with pytest.raises(ValueError, match="重复"):
            submit(orch)
        assert orch.drain_messages() == []

        def reject(payload):
            raise ValueError("拒绝准入")

        monkeypatch.setattr(orch.stages[1], "add_request", reject)
        with pytest.raises(ValueError) as exc:
            submit(orch, "B")
        assert orch.drain_messages() == [OutputMessage("B", status=RequestStatus.FAILED, error=exc.value)]
        orch.abort("A")
        assert orch.drain_messages() == [OutputMessage("A", status=RequestStatus.ABORTED)]


def test_shared_failure_preserves_original_error(monkeypatch):
    orch = pipeline()

    def fail(batch):
        raise ValueError("执行失败")

    def cleanup(req_id):
        raise RuntimeError("清理失败")

    with orch.capture_messages():
        submit(orch)
        submit(orch, "B")
        monkeypatch.setattr(orch.stages[0], "decode_fn", fail)
        monkeypatch.setattr(orch.stages[1], "abort", cleanup)
        with pytest.raises(ValueError, match="执行失败") as exc:
            orch.step()
        messages = orch.drain_messages()
        assert sorted(m.req_id for m in messages) == ["A", "B"]
        assert all(m.status is RequestStatus.FAILED and m.error is exc.value for m in messages)
        assert not orch.has_pending()


def test_capture_is_exclusive_and_scoped():
    orch = pipeline()
    submit(orch)
    list(orch.run_until_complete())
    with orch.capture_messages():
        assert orch.drain_messages() == []
        with pytest.raises(RuntimeError):
            with orch.capture_messages():
                pytest.fail("不应允许多个消费者")
        submit(orch)
        orch.abort("A")
    with pytest.raises(RuntimeError):
        orch.drain_messages()
    with orch.capture_messages():
        assert orch.drain_messages() == []


def test_isolated_failure_only_notifies_affected_consumer(monkeypatch):
    orch = pipeline()
    stage = orch.stages[1]

    def fail(batch):
        stage.failed_req_id = batch[0].req_id
        raise ValueError("单请求执行失败")

    with orch.capture_messages():
        submit(orch)
        submit(orch, "B")
        orch.step()
        orch.drain_messages()
        with monkeypatch.context() as patch:
            patch.setattr(stage, "decode_fn", fail)
            with pytest.raises(ValueError) as exc:
                orch.step()
        assert orch.drain_messages() == [OutputMessage("A", status=RequestStatus.FAILED, error=exc.value)]
        output, = orch.step()
        assert orch.drain_messages() == [
            OutputMessage("B", output=output), OutputMessage("B", status=RequestStatus.FINISHED),
        ]


def test_abort_cleanup_failure_is_not_reported_as_success(monkeypatch):
    orch = pipeline()

    def fail(req_id):
        raise RuntimeError("清理失败")

    with orch.capture_messages():
        state = submit(orch)
        monkeypatch.setattr(orch.processors[0, 1], "cleanup", fail)
        with pytest.raises(RuntimeError, match="清理失败") as exc:
            orch.abort("A")
        orch.abort("A")
        assert state.status is RequestStatus.FAILED
        assert orch.drain_messages() == [OutputMessage("A", status=RequestStatus.FAILED, error=exc.value)]
