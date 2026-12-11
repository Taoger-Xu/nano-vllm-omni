"""HuggingFace 原版 Qwen2.5-Omni-3B 参考推理脚本（用于对齐精度、维度与延迟基线）。"""

from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor


def save_wav_24k(waveform: np.ndarray, output_path: Path, sample_rate: int = 24000) -> None:
    """使用标准库 wave 保存 16-bit PCM 单声道音频，避免额外音频库依赖。"""
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    wav = np.clip(wav, -1.0, 1.0)
    pcm16 = (wav * 32767.0).astype(np.int16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def print_model_architecture_summary(model: Qwen2_5OmniForConditionalGeneration) -> None:
    """打印 Thinker / Talker 的关键维度信息，供后续编写 ARModelRunner 对齐使用。"""
    cfg = model.config
    thinker_txt = cfg.thinker_config.text_config
    talker_cfg = cfg.talker_config

    print("=== 模型架构维度摘要 ===")
    print(
        f"[Stage 0 - Thinker] hidden_size={thinker_txt.hidden_size}, "
        f"layers={thinker_txt.num_hidden_layers}, "
        f"q_heads={thinker_txt.num_attention_heads}, "
        f"kv_heads={thinker_txt.num_key_value_heads}, "
        f"vocab={thinker_txt.vocab_size}"
    )
    print(
        f"[Stage 1 - Talker ] hidden_size={talker_cfg.hidden_size}, "
        f"layers={talker_cfg.num_hidden_layers}, "
        f"q_heads={talker_cfg.num_attention_heads}, "
        f"kv_heads={talker_cfg.num_key_value_heads}, "
        f"vocab={talker_cfg.vocab_size}"
    )
    print(f"[Stage 2 - Token2Wav] has_token2wav={hasattr(model, 'token2wav')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen2.5-Omni-3B HuggingFace 参考脚本")
    parser.add_argument("--model-path", type=str, default="/root/models/Qwen2.5-Omni-3B")
    parser.add_argument("--prompt", type=str, default="请用简短的两句话介绍一下什么是全模态大模型。")
    parser.add_argument("--speaker", type=str, default="Chelsie")
    parser.add_argument("--output-wav", type=str, default="/root/nano-vllm-omni/ref_output.wav")
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
    ).to("cuda:0")
    model.eval()
    t_load = time.perf_counter() - t_load0
    print(f"模型加载完成，耗时: {t_load:.2f}s | 显存占用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print_model_architecture_summary(model)

    # 构造标准对话输入（Qwen2.5-Omni 推荐保留系统提示词以启用语音输出）
    conversation = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are Qwen, a virtual human developed by the Qwen Team, "
                        "Alibaba Group, capable of perceiving auditory and visual inputs, "
                        "as well as generating text and speech."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": args.prompt}],
        },
    ]

    text_prompt = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(text=text_prompt, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])
    print(f"输入 prompt token 长度: {prompt_len}")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        text_ids, audio = model.generate(
            **inputs,
            speaker=args.speaker,
            return_audio=True,
            thinker_max_new_tokens=128,
            talker_max_new_tokens=512,
            thinker_do_sample=False,
        )
    torch.cuda.synchronize()
    e2e = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    gen_ids = text_ids[:, prompt_len:]
    decoded_text = processor.batch_decode(
        gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    audio_np = audio.detach().float().cpu().numpy().reshape(-1)
    duration_s = len(audio_np) / 24000.0
    rtf = e2e / duration_s if duration_s > 0 else float("inf")

    wav_path = Path(args.output_wav)
    save_wav_24k(audio_np, wav_path, sample_rate=24000)

    print("\n=== 推理结果（HF Reference）===")
    print(f"生成文本 ({gen_ids.shape[1]} tokens): {decoded_text}")
    print(f"生成音频: shape={audio_np.shape}, 时长={duration_s:.2f}s, 保存至={wav_path}")
    print(f"端到端耗时 E2EL={e2e:.2f}s | 整体 RTF={rtf:.2f} | 峰值显存={peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
