"""按 Chunk 自回归、按 Step 扩散的通用执行契约。"""

from nano_vllm_omni.stages.causal_diffusion.engine import ARDiffusionEngine
from nano_vllm_omni.stages.causal_diffusion.executor import ARDiffusionExecutor
from nano_vllm_omni.stages.causal_diffusion.model_runner import ARDiffusionModelRunner
from nano_vllm_omni.stages.causal_diffusion.protocol import ARDiffusionPipelineProtocol
from nano_vllm_omni.stages.causal_diffusion.stage import CausalDiffusionStage
from nano_vllm_omni.stages.causal_diffusion.state import (
    ARDiffusionSession,
    ARDiffusionStepCommand,
    ARDiffusionStepResult,
    CausalDiffusionRequestState,
)

__all__ = [
    "ARDiffusionEngine",
    "ARDiffusionExecutor",
    "ARDiffusionModelRunner",
    "ARDiffusionPipelineProtocol",
    "ARDiffusionSession",
    "ARDiffusionStepCommand",
    "ARDiffusionStepResult",
    "CausalDiffusionRequestState",
    "CausalDiffusionStage",
]
