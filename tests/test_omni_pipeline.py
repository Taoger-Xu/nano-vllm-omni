"""通过显式装配的 CPU 流水线验证统一入口的模型适配契约。"""

import pytest

from nano_vllm_omni import (
    GenStage,
    Omni,
    OmniOutput,
    OmniPipeline,
    Orchestrator,
    PipelineConfig,
    StageConfig,
    StageExecutionType,
    StagePayload,
)


class EchoPipeline:
    """无需继承协议，直接将字符编码透传给解码阶段。"""

    def __init__(self) -> None:
        stage = StageConfig(0, "echo", StageExecutionType.GENERATION,
                            final_output=True, final_output_type="text")
        config = PipelineConfig("", "echo", (stage,), device="cpu")
        self.orchestrator = Orchestrator(config, {0: GenStage(stage, lambda batch: batch)})

    def prepare_request(self, request: str, req_id: str) -> StagePayload:
        return StagePayload(req_id=req_id, stage_id=0, token_ids=list(map(ord, request)),
                            is_finished=True)

    def build_result(self, outputs: list[OmniOutput]) -> str:
        return "".join(chr(token) for out in outputs for token in out.token_ids)


def test_pipeline_round_trip() -> None:
    pipeline: OmniPipeline[str, str] = EchoPipeline()
    runtime = pipeline.orchestrator
    for req_id, text in (("a", "杭州"), ("b", "苏州")):
        assert runtime.submit(pipeline.prepare_request(text, req_id)) == req_id

    outputs = list(runtime.run_until_complete())
    assert [(out.req_id, out.finished) for out in outputs] == [("a", True), ("b", True)]
    assert [pipeline.build_result([out]) for out in outputs] == ["杭州", "苏州"]
    assert not runtime.has_pending()


def test_omni_sync_and_stream() -> None:
    omni = Omni(EchoPipeline())
    assert omni.generate("杭州") == "杭州"
    assert omni.generate_batch(["杭州", "苏州"]) == ["杭州", "苏州"]
    events = list(omni.stream("杭州"))
    assert events[0].elapsed_s is not None
    assert omni.pipeline.build_result(events) == "杭州"


def test_stream_close_and_reuse() -> None:
    """上游已返回文字时关闭，队列中尚未交付的下游输入也必须回收。"""
    pipeline = EchoPipeline()
    first = pipeline.orchestrator.pipeline_config.stages[0]
    second = StageConfig(
        1, "second", StageExecutionType.GENERATION, input_sources=(0,),
        final_output=True, final_output_type="audio",
    )
    runtime = Orchestrator(
        PipelineConfig("", "echo", (first, second), device="cpu"),
        {0: GenStage(first, lambda batch: batch), 1: GenStage(second, lambda batch: batch)},
    )
    pipeline.orchestrator = runtime
    omni = Omni(pipeline)
    stream = omni.stream("杭州")
    assert next(stream).modality == "text"
    assert runtime.connector.has_pending()
    with pytest.raises(RuntimeError):
        omni.generate("抢占")
    stream.close()
    assert not runtime.has_pending()
    events = list(omni.stream("苏州"))
    assert [out.modality for out in events] == ["text", "audio"]
    assert all(out.req_id == "req-2" for out in events)


def test_failed_batch_releases_submitted_requests(monkeypatch) -> None:
    pipeline = EchoPipeline()
    omni = Omni(pipeline)
    prepare = pipeline.prepare_request

    def fail_second(request, req_id):
        if request == "错误":
            raise ValueError("输入错误")
        return prepare(request, req_id)

    monkeypatch.setattr(pipeline, "prepare_request", fail_second)
    with pytest.raises(ValueError, match="输入错误"):
        omni.generate_batch(["杭州", "错误"])
    assert not omni.orchestrator.has_pending()
    assert omni.generate("苏州") == "苏州"


def test_batch_keeps_empty_and_out_of_order_results(monkeypatch) -> None:
    """首条请求没有输出，后两条逆序完成，仍按输入顺序聚合。"""
    omni = Omni(EchoPipeline())
    events = [
        OmniOutput("req-3", "text", token_ids=[67]),
        OmniOutput("req-2", "text", token_ids=[66]),
    ]
    monkeypatch.setattr(omni.orchestrator, "submit", lambda payload: payload.req_id)
    monkeypatch.setattr(omni.orchestrator, "run_until_complete", lambda: iter(events))
    assert omni.generate_batch(["", "B", "C"]) == ["", "B", "C"]


def test_stream_does_not_allocate_result_buffers(monkeypatch) -> None:
    """流式路径无需为完整结果创建输出容器。"""
    from nano_vllm_omni.entrypoints import omni as entrypoint

    def unexpected_buffer(req_id):
        pytest.fail(f"流式请求 {req_id} 创建了聚合容器")

    monkeypatch.setattr(entrypoint, "OmniRequestOutputs", unexpected_buffer)
    assert list(Omni(EchoPipeline()).stream("杭"))[0].token_ids == [ord("杭")]
