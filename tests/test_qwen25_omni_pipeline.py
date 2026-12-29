"""用轻量权重替身验证 Qwen 流水线装配、统一入口和事件计时。"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nano_vllm_omni import Omni, OmniOutput, OmniPipeline, PayloadMetaKeys
from nano_vllm_omni.models.qwen2_5_omni import (
    Qwen25OmniPipeline,
    Qwen25OmniRequest,
    Qwen25OmniResult,
    build_qwen25_omni_pipeline_config,
)
from nano_vllm_omni.entrypoints import omni as omni_module


@pytest.fixture
def omni(monkeypatch):
    """替换权重下载，保留实际流水线、阶段与处理器的装配过程。"""
    cfg = SimpleNamespace(num_hidden_layers=1, num_attention_heads=1,
                          num_key_value_heads=1, hidden_size=8, rope_scaling={})
    model = Mock()
    model.config.thinker_config = SimpleNamespace(text_config=cfg)
    model.config.talker_config = cfg
    model.token2wav = torch.nn.Linear(1, 1).bfloat16()
    hf = Mock()
    hf.Qwen2_5OmniForConditionalGeneration.from_pretrained.return_value.to.return_value = model
    processor = hf.Qwen2_5OmniProcessor.from_pretrained.return_value
    processor.return_value = {"input_ids": torch.tensor([[1, 2]]), "pixel_values": torch.ones(1)}
    processor.tokenizer.decode.side_effect = lambda ids, **kwargs: "".join(map(str, ids))
    monkeypatch.setitem(sys.modules, "transformers", hf)
    config = build_qwen25_omni_pipeline_config("mini", device="cpu", kvcache_block_size=4)
    return Omni(Qwen25OmniPipeline.from_pretrained("mini", config, thinker_kv_blocks=2, talker_kv_blocks=2))


def test_qwen_pipeline_contract(omni: Omni[Qwen25OmniRequest, Qwen25OmniResult]) -> None:
    pipeline: OmniPipeline[Qwen25OmniRequest, Qwen25OmniResult] = omni.pipeline
    assert isinstance(pipeline, Qwen25OmniPipeline)
    assert omni.orchestrator is pipeline.orchestrator
    assert pipeline.hf_model.token2wav.weight.dtype == torch.float32
    request = Qwen25OmniRequest("杭州", images=["图片"], speaker="A")
    payload = pipeline.prepare_request(request, "a")
    assert (payload.req_id, payload.stage_id, payload.token_ids) == ("a", 0, [1, 2])
    assert payload.metadata[PayloadMetaKeys.SPEAKER] == "A"
    assert payload.multi_modal_data is not None
    assert payload.multi_modal_data["pixel_values"].item() == 1
    result = pipeline.build_result([OmniOutput("a", "text", token_ids=[1])])
    assert result.text == "1" and result.req_id == "a"
    with pytest.raises(ValueError):
        pipeline.build_result([OmniOutput("a", "text"), OmniOutput("b", "audio")])


def test_qwen_batch_timing_and_order(omni, monkeypatch):
    runtime = omni.orchestrator
    events = [
        OmniOutput("req-1", "text", token_ids=[1]),
        OmniOutput("req-1", "audio", audio=torch.zeros(0)),
        OmniOutput("req-2", "audio", audio=torch.zeros(0), finished=True),
        OmniOutput("req-1", "audio", audio=torch.tensor([1.0])),
        OmniOutput("req-1", "text", token_ids=[2], finished=True),
        OmniOutput("req-1", "audio", audio=torch.tensor([2.0]), finished=True),
    ]
    monkeypatch.setattr(runtime, "submit", Mock())
    monkeypatch.setattr(runtime, "run_until_complete", lambda: iter(events))
    clock = iter(range(10, 18))
    monkeypatch.setattr(omni_module, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    assert omni.generate_batch([]) == []
    a, b = omni.generate_batch([Qwen25OmniRequest("杭州"), Qwen25OmniRequest("苏州")])
    assert (a.req_id, b.req_id) == ("req-1", "req-2")
    assert a.text == "12" and a.audio.tolist() == [1, 2]
    assert (a.ttft_s, a.ttfp_s, a.e2e_s) == (1, 4, 6)
    assert a.sample_rate == 24000 and a.rtf == pytest.approx(6 * 24000 / 2)
    assert (b.ttft_s, b.ttfp_s, b.e2e_s) == (3, 3, 3)
    assert b.audio.numel() == 0 and b.rtf == float("inf")


def test_qwen_generate_without_outputs(omni, monkeypatch):
    monkeypatch.setattr(omni.orchestrator, "submit", Mock())
    monkeypatch.setattr(omni.orchestrator, "run_until_complete", lambda: iter(()))
    clock = iter([2.0, 5.0])
    monkeypatch.setattr(omni_module, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    result = omni.generate(Qwen25OmniRequest("杭州"))
    assert result.req_id == "req-1"
    assert (result.ttft_s, result.ttfp_s, result.e2e_s) == (3, 3, 3)


def _decode_bytes(ids, *, skip_special_tokens, clean_up_tokenization_spaces):
    """用字节级分词模拟跨 Token 的字符，256 表示特殊结束符。"""
    assert skip_special_tokens and not clean_up_tokenization_spaces
    return bytes(i for i in ids if i != 256).decode(errors="replace")


def test_qwen_stream_text_and_audio(omni, monkeypatch):
    omni.pipeline.hf_processor.tokenizer.decode.side_effect = _decode_bytes
    text = "杭州 🌅 ."
    ids = list(text.encode()) + [256]
    events = [OmniOutput("req-1", "text", token_ids=[i], finished=i == 256) for i in ids]
    audio = OmniOutput("req-1", "audio", audio=torch.ones(2), sample_rate=24000)
    events.insert(1, audio)
    events.append(OmniOutput("req-1", "audio", audio=torch.zeros(1), finished=True))
    monkeypatch.setattr(omni.orchestrator, "submit", Mock())
    monkeypatch.setattr(omni.orchestrator, "run_until_complete", lambda: iter(events))
    outputs = list(omni.stream(Qwen25OmniRequest("导览")))
    assert outputs[1] is audio and audio.text is None
    chunks = [o.text for o in outputs if o.modality == "text"]
    assert chunks[:3] == ["", "", "杭"] and chunks[-1] == ""
    result = omni.pipeline.build_result(outputs)
    assert "".join(chunks) == result.text == text
    assert result.text_token_ids == ids and result.audio.tolist() == [1, 1, 0]


def test_qwen_decoder_isolation_and_flush(omni):
    omni.pipeline.hf_processor.tokenizer.decode.side_effect = _decode_bytes
    a = omni.pipeline.create_text_decoder()
    b = omni.pipeline.create_text_decoder()
    assert a([0xe6], False) == ""
    assert b([65], False) == "A"
    assert a([0x9d, 0xad], True) == "杭"
    assert b([0xf0], False) == ""
    assert b([], True) == "\ufffd"


def test_qwen_stream_cancel_discards_partial_character(omni, monkeypatch):
    omni.pipeline.hf_processor.tokenizer.decode.side_effect = _decode_bytes
    batches = iter([[OmniOutput("req-1", "text", token_ids=[0xe6])],
                    [OmniOutput("req-2", "text", token_ids=[65], finished=True)]])
    monkeypatch.setattr(omni.orchestrator, "submit", Mock())
    monkeypatch.setattr(omni.orchestrator, "run_until_complete", lambda: iter(next(batches)))
    abort = Mock()
    monkeypatch.setattr(omni.orchestrator, "abort", abort)
    request = Qwen25OmniRequest("导览")
    stream = omni.stream(request)
    assert next(stream).text == ""
    stream.close()
    abort.assert_called_once_with("req-1")
    assert [o.text for o in omni.stream(request)] == ["A"]
