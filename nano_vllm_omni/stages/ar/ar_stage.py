"""基于 PagedAttention 的自回归阶段实现（ARStage）。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from nano_vllm_omni.config import SamplingParams, StageConfig
from nano_vllm_omni.payload import StageOutput, StagePayload
from nano_vllm_omni.stages.ar.block_manager import BlockManager
from nano_vllm_omni.stages.ar.scheduler import ARScheduler
from nano_vllm_omni.stages.ar.sequence import OmniSequence
from nano_vllm_omni.stages.base import BaseStage


class BaseARModelRunner(ABC):
    """ARStage 的底层执行器接口（负责前向计算、Paged KV 读写与采样）。"""

    @abstractmethod
    def run(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
        """执行一步 Prefill 或 Decode。

        返回：
        - ``token_ids``：与 ``seqs`` 一一对应的本步采样 token ID 列表；
        - ``aux_list``：与 ``seqs`` 一一对应的辅助张量字典列表（如 ``hidden_states`` / ``embed``）。
        """


class ARStage(BaseStage):
    """整合 BlockManager、ARScheduler 与 ModelRunner 的自回归 Stage。"""

    def __init__(
        self,
        config: StageConfig,
        model_runner: BaseARModelRunner,
        num_kvcache_blocks: int,
        eos_token_id: int | None = None,
        enable_prefix_caching: bool = True,
    ) -> None:
        super().__init__(config)
        self.model_runner = model_runner
        self.block_manager = BlockManager(
            num_blocks=num_kvcache_blocks,
            block_size=config.kvcache_block_size,
            enable_prefix_caching=enable_prefix_caching,
        )
        self.scheduler = ARScheduler(
            config=config,
            block_manager=self.block_manager,
            eos_token_id=eos_token_id,
        )
        self._step_counters: dict[str, int] = {}

    def add_request(self, payload: StagePayload) -> None:
        sampling_params = payload.metadata.get("sampling_params")
        if not isinstance(sampling_params, SamplingParams):
            sampling_params = self.config.default_sampling_params

        seq = OmniSequence(
            req_id=payload.req_id,
            token_ids=payload.token_ids,
            sampling_params=sampling_params,
            block_size=self.config.kvcache_block_size,
            inputs_embeds=payload.tensors.get("inputs_embeds"),
            multi_modal_data=payload.multi_modal_data,
            metadata=payload.metadata,
        )
        self._step_counters[payload.req_id] = 0
        self.scheduler.add(seq)

    def update_request(self, payload: StagePayload) -> None:
        """在 async_chunk 模式下，向运行中的序列追加上游新吐出的条件向量（如 Thinker 逐字提词器）。"""
        seq = self.scheduler.get_sequence(payload.req_id)
        if seq is None:
            return

        chunk = payload.tensors.get("trailing_text_chunk")
        if isinstance(chunk, torch.Tensor) and chunk.shape[0] > 0:
            existing = seq.metadata.get("trailing_text_hidden")
            if isinstance(existing, torch.Tensor) and existing.shape[0] > 0:
                seq.metadata["trailing_text_hidden"] = torch.cat(
                    [existing, chunk.to(device=existing.device, dtype=existing.dtype)],
                    dim=0,
                )
            else:
                seq.metadata["trailing_text_hidden"] = chunk

        if payload.is_finished:
            seq.metadata["upstream_finished"] = True

    def step(self) -> list[StageOutput]:
        if not self.scheduler.has_pending():
            return []

        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            # 所有活跃序列均在等待上游流式新块，本轮跳过执行
            return []
        token_ids, aux_list = self.model_runner.run(seqs, is_prefill)
        if len(token_ids) != len(seqs) or len(aux_list) != len(seqs):
            raise RuntimeError(
                f"ARModelRunner 返回长度不匹配：seqs={len(seqs)}, "
                f"token_ids={len(token_ids)}, aux_list={len(aux_list)}"
            )

        finished_flags = self.scheduler.postprocess(seqs, token_ids)

        outputs: list[StageOutput] = []
        for seq, tok, step_aux, is_done in zip(seqs, token_ids, aux_list, finished_flags):
            if step_aux:
                seq.record_aux_outputs(step_aux)

            chunk_idx = self._step_counters.get(seq.req_id, 0)
            self._step_counters[seq.req_id] = chunk_idx + 1

            out_tensors = dict(step_aux)
            # 当请求在本 Stage 完成时，如累计了多步辅助张量，方便下游处理器读取
            if is_done:
                self._step_counters.pop(seq.req_id, None)

            outputs.append(
                StageOutput(
                    req_id=seq.req_id,
                    stage_id=self.stage_id,
                    payload=StagePayload(
                        req_id=seq.req_id,
                        stage_id=self.stage_id,
                        chunk_idx=chunk_idx,
                        is_finished=is_done,
                        token_ids=[tok],
                        tensors=out_tensors,
                        metadata=dict(seq.metadata),
                    ),
                    finished=is_done,
                )
            )
        return outputs

    def has_pending(self) -> bool:
        return self.scheduler.has_pending()

    def abort(self, req_id: str) -> None:
        self._step_counters.pop(req_id, None)
        self.scheduler.abort(req_id)
