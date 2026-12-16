"""控制面编排器（Orchestrator）：驱动多 Stage 全模态流水线执行。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import time
from typing import Any

from nano_vllm_omni.config import PipelineConfig
from nano_vllm_omni.connector import BaseConnector, InProcessQueueConnector
from nano_vllm_omni.payload import (
    OmniOutput,
    PayloadMetaKeys,
    PayloadTensorKeys,
    StageOutput,
    StagePayload,
)
from nano_vllm_omni.processor import BaseStageInputProcessor, PassthroughProcessor
from nano_vllm_omni.stages.base import BaseStage


@dataclass
class StageTrace:
    """单个 Stage 的轻量运行剖析指标（零额外依赖，便于性能定位与 Agent 基准对比）。"""

    stage_id: int
    model_stage: str
    step_count: int = 0
    output_count: int = 0
    total_time_s: float = 0.0

    def to_json_dict(self) -> dict[str, Any]:
        """导出 JSON 兼容的 Stage 性能摘要。"""
        avg_ms = (self.total_time_s / self.step_count * 1000.0) if self.step_count > 0 else 0.0
        return {
            "stage_id": self.stage_id,
            "model_stage": self.model_stage,
            "step_count": self.step_count,
            "output_count": self.output_count,
            "total_time_s": round(self.total_time_s, 6),
            "avg_step_ms": round(avg_ms, 3),
        }


class Orchestrator:
    """按照 PipelineConfig 协调多个异构 Stage 交替推进。

    采用下游优先（按 stage_id 从大到小）的调度顺序，确保下游解码器优先消费
    已就绪的分块并尽快吐出结果，从而压低首包延迟（TTFP）。
    """

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        stages: dict[int, BaseStage],
        processors: dict[tuple[int, int], BaseStageInputProcessor] | None = None,
        connector: BaseConnector | None = None,
    ) -> None:
        self.pipeline_config = pipeline_config
        self.stages = stages
        self.connector: BaseConnector = connector or InProcessQueueConnector()
        self._downstream = pipeline_config.downstream_map()
        self._entry_stage_ids = pipeline_config.entry_stage_ids()
        self._stage_order_downstream_first = sorted(stages.keys(), reverse=True)

        # 校验传入的 Stage 实例集合是否与 PipelineConfig 完全匹配
        expected_ids = {s.stage_id for s in pipeline_config.stages}
        if set(stages.keys()) != expected_ids:
            raise ValueError(
                f"Stage instances {set(stages.keys())} do not match PipelineConfig {expected_ids}"
            )

        # 未显式指定处理器的边，默认使用 PassthroughProcessor 透传
        self.processors: dict[tuple[int, int], BaseStageInputProcessor] = dict(processors or {})
        for src_id, dst_ids in self._downstream.items():
            for dst_id in dst_ids:
                self.processors.setdefault((src_id, dst_id), PassthroughProcessor(dst_id))

        # 记录 (req_id, stage_id) 是否已经完成首次 add_request，用于区分首次提交与后续流式追加
        self._active_req_stages: set[tuple[str, int]] = set()
        self._aborted_reqs: set[str] = set()
        self.stage_traces: dict[int, StageTrace] = {
            s.stage_id: StageTrace(stage_id=s.stage_id, model_stage=s.model_stage)
            for s in pipeline_config.stages
        }

    def reset_traces(self) -> None:
        """清空所有 Stage 的累计步数与耗时统计（用于新一轮基准测试）。"""
        for s in self.pipeline_config.stages:
            self.stage_traces[s.stage_id] = StageTrace(
                stage_id=s.stage_id, model_stage=s.model_stage
            )

    def trace_summary(self) -> dict[int, dict[str, Any]]:
        """返回按 stage_id 排序的纯 JSON 性能摘要（步数、产出数、累计耗时、单步均耗）。"""
        return {
            sid: self.stage_traces[sid].to_json_dict()
            for sid in sorted(self.stage_traces.keys())
        }

    def submit(self, payload: StagePayload) -> str:
        """向所有入口 Stage（input_sources == ()）提交用户请求，返回 req_id。"""
        if not self._entry_stage_ids:
            raise RuntimeError("PipelineConfig has no entry stage (input_sources == ())")
        self._aborted_reqs.discard(payload.req_id)
        for entry_id in self._entry_stage_ids:
            entry_payload = StagePayload(
                req_id=payload.req_id,
                stage_id=entry_id,
                chunk_idx=payload.chunk_idx,
                is_finished=payload.is_finished,
                token_ids=list(payload.token_ids),
                tensors=dict(payload.tensors),
                multi_modal_data=payload.multi_modal_data,
                metadata=dict(payload.metadata),
            )
            self.stages[entry_id].add_request(entry_payload)
            self._active_req_stages.add((payload.req_id, entry_id))
        return payload.req_id

    def _deliver_incoming(self, stage_id: int) -> None:
        stage_cfg = self.pipeline_config.get_stage(stage_id)
        stage = self.stages[stage_id]
        for src_id in stage_cfg.input_sources:
            for payload in self.connector.get_all(src_id, stage_id):
                if payload.req_id in self._aborted_reqs:
                    continue
                key = (payload.req_id, stage_id)
                if key not in self._active_req_stages:
                    stage.add_request(payload)
                    self._active_req_stages.add(key)
                else:
                    stage.update_request(payload)

    def _to_omni_output(self, stage_output: StageOutput) -> OmniOutput:
        stage_cfg = self.pipeline_config.get_stage(stage_output.stage_id)
        modality = stage_cfg.final_output_type or "unknown"
        p = stage_output.payload
        return OmniOutput(
            req_id=stage_output.req_id,
            modality=modality,
            text=p.metadata.get(PayloadMetaKeys.TEXT),
            audio=p.tensors.get(PayloadTensorKeys.AUDIO_WAVEFORM),
            sample_rate=p.metadata.get(PayloadMetaKeys.SAMPLE_RATE),
            image=(
                p.tensors.get(PayloadTensorKeys.IMAGE)
                if PayloadTensorKeys.IMAGE in p.tensors
                else p.metadata.get(PayloadMetaKeys.IMAGE)
            ),
            video=p.tensors.get(PayloadTensorKeys.VIDEO),
            fps=p.metadata.get(PayloadMetaKeys.FPS),
            token_ids=list(p.token_ids),
            chunk_idx=p.chunk_idx,
            finished=stage_output.finished,
        )

    def step(self) -> list[OmniOutput]:
        """执行一轮下游优先调度，返回本轮收集到的所有最终多模态输出。"""
        emitted: list[OmniOutput] = []

        for stage_id in self._stage_order_downstream_first:
            self._deliver_incoming(stage_id)
            stage = self.stages[stage_id]
            if not stage.has_pending():
                continue

            stage_cfg = self.pipeline_config.get_stage(stage_id)
            t0 = time.perf_counter()
            outputs = stage.step()
            dt = time.perf_counter() - t0
            trace = self.stage_traces[stage_id]
            trace.step_count += 1
            trace.output_count += len(outputs)
            trace.total_time_s += dt
            for stage_output in outputs:
                if stage_output.req_id in self._aborted_reqs:
                    continue

                if stage_cfg.final_output:
                    emitted.append(self._to_omni_output(stage_output))

                for dst_id in self._downstream[stage_id]:
                    proc = self.processors[(stage_id, dst_id)]
                    next_payloads = proc.process(
                        stage_output,
                        async_chunk=self.pipeline_config.async_chunk,
                    )
                    for next_payload in next_payloads:
                        self.connector.put(stage_id, dst_id, next_payload)
                    if stage_output.finished:
                        proc.cleanup(stage_output.req_id)

                if stage_output.finished:
                    self._active_req_stages.discard((stage_output.req_id, stage_id))

        return emitted

    def has_pending(self) -> bool:
        return self.connector.has_pending() or any(
            stage.has_pending() for stage in self.stages.values()
        )

    def run_until_complete(self) -> Iterator[OmniOutput]:
        """持续推进 step()，直到所有 Stage 和 Connector 队列全部清空，并流式产出结果。"""
        while self.has_pending():
            for output in self.step():
                yield output

    def abort(self, req_id: str) -> None:
        """向所有 Stage、Connector 和 Processor 广播取消该请求。"""
        self._aborted_reqs.add(req_id)
        self.connector.drop_request(req_id)
        for stage in self.stages.values():
            stage.abort(req_id)
        for proc in self.processors.values():
            proc.cleanup(req_id)
        self._active_req_stages = {
            key for key in self._active_req_stages if key[0] != req_id
        }
