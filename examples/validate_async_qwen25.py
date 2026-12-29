"""在单张 GPU 上比较 Qwen2.5-Omni 的同步、异步与流式推理。"""

import asyncio
import gc
import json
from argparse import ArgumentParser
from pathlib import Path
from contextlib import aclosing

import torch

from nano_vllm_omni import AsyncOmni, Omni
from nano_vllm_omni.models.qwen2_5_omni import (
    Qwen25OmniPipeline, Qwen25OmniRequest, build_qwen25_omni_pipeline_config,
)


def report(label, result):
    assert result.text_token_ids and result.text
    assert result.sample_rate == 24000 and result.audio.numel()
    assert torch.isfinite(result.audio).all() and result.audio.abs().max() > 0
    print(label, result.text, result.audio.numel(), "采样点",
          {key: getattr(result, key) for key in ("ttft_s", "ttfp_s", "e2e_s", "rtf")})


def compare(label, expected, actual):
    """输出首个差异位置，区分入口变化与批形状变化。"""
    left, right = expected.text_token_ids, actual.text_token_ids
    if left == right:
        print(label, len(left), "个文本 token 完全一致")
        return True
    pos = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
    print(label, "首次差异（从 0 开始）", pos, left[pos:pos + 1], right[pos:pos + 1])
    return False


def memory():
    gc.collect()
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


async def verify(pipe, output_dir=None):
    a = Qwen25OmniRequest("请用一句话介绍杭州。")
    b = Qwen25OmniRequest("请用一句话介绍北京。")
    torch.manual_seed(42)
    sync = Omni(pipe)
    ref = sync.generate(a)
    report("同步", ref)
    torch.manual_seed(42)
    ref_b = sync.generate(b)
    report("同步北京", ref_b)
    torch.manual_seed(42)
    batch = sync.generate_batch([a, b])
    for single, batched in zip((ref, ref_b), batch):
        report("同步批量", batched)
        compare("同步单条与批量", single, batched)
    async with AsyncOmni(pipe) as omni:
        torch.manual_seed(42)
        result = await omni.generate(a)
        report("异步", result)
        assert compare("杭州单条同步与异步", ref, result)
        assert result.audio.shape == ref.audio.shape
        torch.manual_seed(42)
        events = [e async for e in omni.stream(a)]
        chunks = [e.audio for e in events if e.audio is not None and e.audio.numel()]
        print("流式音频块", [x.numel() for x in chunks])
        assert len(chunks) > 1 and sum(x.numel() for x in chunks) == ref.audio.numel()
        assert all(torch.isfinite(x).all() for x in chunks)
        assert "".join(e.text or "" for e in events) == ref.text
        assert [t for e in events if e.modality == "text" for t in e.token_ids] == ref.text_token_ids
        stream_audio = torch.cat(chunks)
        for label, audio in (("异步", result.audio), ("流式", stream_audio)):
            print(label, "相对同步波形的最大绝对误差", (audio - ref.audio).abs().max().item())
        if output_dir is not None:
            import soundfile as sf
            output_dir.mkdir(exist_ok=True, parents=True)
            for name, audio in (("sync", ref.audio), ("async", result.audio), ("stream", stream_audio)):
                sf.write(output_dir / f"{name}.wav", audio.cpu().numpy(), ref.sample_rate, subtype="FLOAT")
        torch.manual_seed(42)
        pair = await asyncio.gather(omni.generate(a, "a"), omni.generate(b, "b"))
        assert [r.req_id for r in pair] == ["a", "b"]
        for r in pair:
            report(r.req_id, r)
        for batched, concurrent in zip(batch, pair):
            compare("同步批量与异步并发 " + concurrent.req_id, batched, concurrent)
        del result, pair, events, chunks
        samples = [memory()]
        for _ in range(5):
            async with aclosing(omni.stream(a, "cancel")) as stream:
                await anext(stream)
                await omni.abort("cancel")
                try:
                    async for _event in stream:
                        pass
                except asyncio.CancelledError:
                    pass
                else:
                    raise AssertionError("未收到取消终态")
            samples.append(memory())
        print("取消前后已分配显存（字节）", samples)
        torch.manual_seed(42)
        reused = await omni.generate(b, "cancel")
        report("复用 ID", reused)
        assert compare("北京单条同步与异步", ref_b, reused)
    assert not pipe.orchestrator.has_pending()
    print("阶段统计", pipe.orchestrator.trace_summary())
    print("峰值显存（字节）", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--output-dir", type=Path, help="保存三种入口的音频")
    args = parser.parse_args()
    path = args.model_path
    dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
    cfg = build_qwen25_omni_pipeline_config(
        path, async_chunk=True, dtype=dtype, thinker_max_tokens=24, talker_max_tokens=80,
    )
    print(torch.cuda.get_device_name(), torch.__version__, json.dumps(cfg.to_json_dict()))
    pipeline = Qwen25OmniPipeline.from_pretrained(path, cfg, thinker_kv_blocks=16, talker_kv_blocks=16)
    asyncio.run(verify(pipeline, args.output_dir))
