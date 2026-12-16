"""按去噪步推进的扩散模型阶段（例如 DiT 去噪 + VAE 解码）。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

from nano_vllm_omni.config import StageConfig
from nano_vllm_omni.payload import PayloadMetaKeys, StageOutput, StagePayload
from nano_vllm_omni.stages.base import BaseStage


@dataclass
class DiffusionRequestState:
    """DiffusionStage 内部维护的单条请求去噪状态。"""

    req_id: str
    payload: StagePayload
    num_steps: int
    current_step: int = 0
    latents: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None
    generator: torch.Generator | None = None
    conditioning: dict[str, Any] = field(default_factory=dict)

    @property
    def current_timestep(self) -> torch.Tensor | None:
        """返回当前去噪步对应的时间步张量（未设置 timesteps 时返回 None）。"""
        if self.timesteps is None or self.current_step >= self.timesteps.shape[0]:
            return None
        return self.timesteps[self.current_step]


@runtime_checkable
class DiffusionTransformerProtocol(Protocol):
    """2D 图像 / 3D 视频 / 世界模型 DiT 主干的显式结构化契约（仿照 PithTrain LayerProtocol）。

    采用 Python Protocol（结构化类型）而非强制多重继承：
    任意 ``nn.Module`` 或 ``diffusers.ModelMixin`` 只要实现该 ``forward`` 签名，
    即自动满足 ``DiffusionStage`` 对去噪主干的接口要求。
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """单步去噪前向：输入 4D/5D 隐变量与条件特征，返回同维度预测速度场或噪声。

        Args:
            hidden_states: 4D 图像隐变量 ``[B, C, H', W']`` 或 5D 视频隐变量 ``[B, C, F', H', W']``。
            timestep: 当前去噪时间步 ``[B]``。
            encoder_hidden_states: 文本/多模态条件特征 ``[B, L_txt, D_txt]``。
            encoder_attention_mask: 可选的条件有效掩码 ``[B, L_txt]``。
        """
        ...


PrepareFn = Callable[[DiffusionRequestState], None]
DenoiseStepFn = Callable[[list[DiffusionRequestState]], None]
DecodeLatentsFn = Callable[[DiffusionRequestState], StagePayload]


class DiffusionStage(BaseStage):
    """兼容 Orchestrator 统一 step() 主循环的逐去噪步阶段。

    单条请求的生命周期：
    1. ``prepare_fn(state)``：编码提示词/条件并初始化噪声隐变量（latents）。
    2. ``denoise_step_fn(active_batch)``：将所有活跃请求推进 1 个去噪步。
    3. ``decode_fn(state)``：去噪完成后（如经 VAE 解码）生成最终 ``StagePayload``。
    """

    def __init__(
        self,
        config: StageConfig,
        prepare_fn: PrepareFn,
        denoise_step_fn: DenoiseStepFn,
        decode_fn: DecodeLatentsFn,
        default_num_steps: int = 20,
    ) -> None:
        super().__init__(config)
        self.prepare_fn = prepare_fn
        self.denoise_step_fn = denoise_step_fn
        self.decode_fn = decode_fn
        self.default_num_steps = default_num_steps

        self._waiting: deque[DiffusionRequestState] = deque()
        self._running: list[DiffusionRequestState] = []

    def add_request(self, payload: StagePayload) -> None:
        num_steps = int(
            payload.metadata.get(PayloadMetaKeys.NUM_INFERENCE_STEPS, self.default_num_steps)
        )
        self._waiting.append(
            DiffusionRequestState(
                req_id=payload.req_id,
                payload=payload,
                num_steps=num_steps,
            )
        )

    def step(self) -> list[StageOutput]:
        # 在不超过本 Stage 并发上限的前提下，准入等待队列中的请求
        while self._waiting and len(self._running) < self.config.max_num_seqs:
            state = self._waiting.popleft()
            self.prepare_fn(state)
            self._running.append(state)

        if not self._running:
            return []

        # 将所有活跃请求统一推进 1 步去噪
        self.denoise_step_fn(self._running)
        for state in self._running:
            state.current_step += 1

        outputs: list[StageOutput] = []
        still_running: list[DiffusionRequestState] = []
        for state in self._running:
            if state.current_step >= state.num_steps:
                out_payload = self.decode_fn(state)
                outputs.append(
                    StageOutput(
                        req_id=state.req_id,
                        stage_id=self.stage_id,
                        payload=out_payload,
                        finished=True,
                    )
                )
            else:
                still_running.append(state)

        self._running = still_running
        return outputs

    def has_pending(self) -> bool:
        return bool(self._waiting or self._running)

    def abort(self, req_id: str) -> None:
        self._waiting = deque(s for s in self._waiting if s.req_id != req_id)
        self._running = [s for s in self._running if s.req_id != req_id]
