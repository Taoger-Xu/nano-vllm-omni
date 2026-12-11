"""自回归采样器：支持 Greedy、Temperature、Top-K、Top-P 与每请求独立种子。"""

from __future__ import annotations

import torch

from nano_vllm_omni.config import SamplingParams


class Sampler:
    """按序列采样参数从 logits [batch_size, vocab_size] 采样下一个 token ID。"""

    def __init__(self) -> None:
        self._generators: dict[tuple[str, int], torch.Generator] = {}

    def _get_generator(self, req_id: str, seed: int, device: torch.device) -> torch.Generator:
        key = (req_id, seed)
        gen = self._generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            self._generators[key] = gen
        return gen

    def cleanup(self, req_id: str) -> None:
        """请求结束或取消时释放该请求的随机数生成器。"""
        for key in [k for k in self._generators if k[0] == req_id]:
            self._generators.pop(key, None)

    @torch.inference_mode()
    def sample(
        self,
        logits: torch.Tensor,
        sampling_params_list: list[SamplingParams],
        req_ids: list[str] | None = None,
    ) -> list[int]:
        """对 batch 内每条序列分别采样 1 个 token ID。"""
        if logits.ndim != 2 or logits.shape[0] != len(sampling_params_list):
            raise ValueError(
                f"logits 形状 {tuple(logits.shape)} 与 batch 大小 {len(sampling_params_list)} 不匹配"
            )

        ids = req_ids or [str(i) for i in range(len(sampling_params_list))]
        results: list[int] = []

        for i, (params, req_id) in enumerate(zip(sampling_params_list, ids)):
            row = logits[i].float()
            if params.temperature <= 0.0:
                results.append(int(torch.argmax(row).item()))
                continue

            row = row / params.temperature

            # Top-K 截断
            if params.top_k > 0 and params.top_k < row.numel():
                topk_vals, _ = torch.topk(row, params.top_k)
                threshold = topk_vals[-1]
                row = row.masked_fill(row < threshold, float("-inf"))

            # Top-P（Nucleus）截断
            if 0.0 < params.top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(row, descending=True)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                remove_mask = cumulative_probs > params.top_p
                # 至少保留概率最高的第 1 个 token
                remove_mask[1:] = remove_mask[:-1].clone()
                remove_mask[0] = False
                sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                row = torch.empty_like(row).scatter_(0, sorted_indices, sorted_logits)

            probs = torch.softmax(row, dim=-1)
            gen = (
                self._get_generator(req_id, params.seed, probs.device)
                if params.seed is not None
                else None
            )
            tok = torch.multinomial(probs, num_samples=1, generator=gen)
            results.append(int(tok.item()))

        return results
