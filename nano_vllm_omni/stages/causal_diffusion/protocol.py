"""Runner 与 AR-Diffusion Pipeline 之间的 Stepwise Execution Protocol。"""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

import torch

from nano_vllm_omni.payload import StagePayload

ModelStateT = TypeVar("ModelStateT")


@runtime_checkable
class ARDiffusionPipelineProtocol(Protocol[ModelStateT]):
    """共享的 Pipeline 为每个 Request 创建独立的 Model State，由 Runner 保存在 Session 中。

    Pipeline 对 Model State 进行 In-place Update。Stage 维护 Chunk 和 Step 进度，判断 Request 是否结束。
    """

    def initialize_state(self, payload: StagePayload) -> ModelStateT:
        """从 StagePayload 创建 Model State，每个 Request 调用一次。"""
        ...

    def prepare_encode(self, state: ModelStateT) -> None:
        """执行 Condition Encoding，并为首个 Chunk 准备初始 Latent。"""
        ...

    def prepare_next_chunk(self, state: ModelStateT) -> None:
        """保留 History，为下一个 Chunk 准备 Conditioning 和初始 Latent，并重置 Sampling Step。"""
        ...

    def denoise_step(self, state: ModelStateT) -> torch.Tensor:
        """在当前 Timestep 执行 Forward Pass，返回 Scheduler 所需的 Prediction。"""
        ...

    def step_scheduler(self, state: ModelStateT, prediction: torch.Tensor) -> bool:
        """Scheduler 根据 Prediction 更新 Latent，仅在当前 Chunk 完成 Denoising 时返回 True。"""
        ...

    def post_decode(self, state: ModelStateT) -> StagePayload:
        """对当前 Chunk 执行 History Commit 和 Decode，返回 StagePayload。"""
        ...

    def close_session(self, state: ModelStateT) -> None:
        """当 Request 完成、取消或失败时，释放该 Session 的 Model State 及相关资源。"""
        ...
