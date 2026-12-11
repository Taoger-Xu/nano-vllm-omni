"""使用 nano-vllm-omni 三阶段引擎运行真实 Qwen2.5-Omni-3B 的端到端示例。"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

from nano_vllm_omni.models.qwen2_5_omni.engine import Qwen25OmniEngine
from nano_vllm_omni.models.qwen2_5_omni.pipeline import build_qwen25_omni_pipeline_config


def save_wav_24k(waveform: np.ndarray, output_path: Path, sample_rate: int = 24000) -> None:
    wav = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (wav * 32767.0).astype(np.int16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="nano-vllm-omni 运行 Qwen2.5-Omni-3B")
    parser.add_argument("--model-path", type=str, default="/root/models/Qwen2.5-Omni-3B")
    parser.add_argument("--prompt", type=str, default="请用简短的两句话介绍一下什么是全模态大模型。")
    parser.add_argument("--speaker", type=str, default="Chelsie")
    parser.add_argument("--async-chunk", action="store_true", help="开启流式分块出声")
    parser.add_argument("--output-wav", type=str, default="/root/nano-vllm-omni/nano_output.wav")
    args = parser.parse_args()

    cfg = build_qwen25_omni_pipeline_config(
        model_path=args.model_path,
        async_chunk=args.async_chunk,
    )
    engine = Qwen25OmniEngine(model_path=args.model_path, pipeline_config=cfg)
    result = engine.generate(prompt=args.prompt, speaker=args.speaker)

    wav_path = Path(args.output_wav)
    save_wav_24k(result.audio.numpy(), wav_path, sample_rate=result.sample_rate)
    duration_s = result.audio.numel() / result.sample_rate

    print("=== nano-vllm-omni 推理结果 ===")
    print(f"生成文本 ({len(result.text_token_ids)} tokens): {result.text}")
    print(f"生成音频: shape={tuple(result.audio.shape)}, 时长={duration_s:.2f}s, 保存至={wav_path}")
    print(
        f"TTFT={result.ttft_s:.2f}s | TTFP={result.ttfp_s:.2f}s | "
        f"E2EL={result.e2e_s:.2f}s | RTF={result.rtf:.2f}"
    )


if __name__ == "__main__":
    main()
