"""控制面编排器（Orchestrator）：驱动多 Stage 全模态流水线执行。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
import time
from threading import get_ident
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
from nano_vllm_omni.request import OrchestratorRequestState, OutputMessage, RequestStatus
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

        # 当前固定流水线的所有阶段都必须执行，用户可见的输出阶段只是其中一部分。
        self._required_stage_ids = frozenset(stages)
        self._final_output_stage_ids = frozenset(s.stage_id for s in pipeline_config.stages if s.final_output)
        self._requests: dict[str, OrchestratorRequestState] = {}
        self._messages: list[OutputMessage] | None = None
        self._owner: int | None = None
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

    @contextmanager
    def capture_messages(self) -> Iterator[None]:
        """供单个运行时驱动者使用。每轮操作后取走消息，退出时释放未读数据。"""
        if self._messages is not None:
            raise RuntimeError("编排器已有消息消费者")
        self._owner = get_ident()
        self._messages = []
        try:
            yield
        finally:
            self._messages = None
            self._owner = None

    def _check_owner(self) -> None:
        if self._owner is not None and self._owner != get_ident():
            raise RuntimeError("编排器由其他线程独占")

    def drain_messages(self) -> list[OutputMessage]:
        """按产生顺序取走增量输出和终态。提交、取消或执行抛错后也应在退出前取走。"""
        self._check_owner()
        if self._messages is None:
            raise RuntimeError("请先通过 capture_messages() 开启消息收集")
        messages, self._messages = self._messages, []
        return messages

    def _terminate(
        self, state: OrchestratorRequestState, status: RequestStatus, error: Exception | None = None
    ) -> None:
        """请求移出活跃索引时只发布一次终态。"""
        del self._requests[state.req_id]
        state.status = status
        if self._messages is not None:
            self._messages.append(OutputMessage(state.req_id, status=status, error=error))

    def get_request_state(self, req_id: str) -> OrchestratorRequestState | None:
        """返回活跃请求的实时状态。终态后移出索引，已获取的引用仍保留最终状态。"""
        return self._requests.get(req_id)

    def submit(self, payload: StagePayload) -> str:
        """向所有入口提交同一请求，部分准入失败时回滚本次提交。"""
        self._check_owner()
        if not self._entry_stage_ids:
            raise RuntimeError("PipelineConfig has no entry stage (input_sources == ())")
        req_id = payload.req_id
        if req_id in self._requests:
            raise ValueError(f"重复提交正在进行的请求: {req_id}")
        state = OrchestratorRequestState(req_id, self._required_stage_ids, self._final_output_stage_ids)
        self._requests[req_id] = state
        try:
            for entry_id in self._entry_stage_ids:
                entry_payload = replace(
                    payload, stage_id=entry_id, token_ids=list(payload.token_ids),
                    tensors=dict(payload.tensors), metadata=dict(payload.metadata),
                )
                self.stages[entry_id].add_request(entry_payload)
                state.active_stage_ids.add(entry_id)
        except Exception as error:
            self._stop(state, RequestStatus.FAILED, error)
            raise
        state.status = RequestStatus.RUNNING
        return req_id

    def _deliver_incoming(self, stage_id: int) -> None:
        stage_cfg = self.pipeline_config.get_stage(stage_id)
        stage = self.stages[stage_id]
        for src_id in stage_cfg.input_sources:
            for payload in self.connector.get_all(src_id, stage_id):
                state = self._requests.get(payload.req_id)
                if state is None:
                    continue
                state.pending_transfers -= 1
                if stage_id in state.finished_stage_ids:
                    continue
                if stage_id in state.active_stage_ids:
                    stage.update_request(payload)
                else:
                    stage.add_request(payload)
                    state.active_stage_ids.add(stage_id)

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
        self._check_owner()
        emitted: list[OmniOutput] = []
        try:
            self._step_stages(emitted)
            # 先验证本轮，再提交终态，避免异常时丢失已标记完成的请求输出。
            completed = []
            for state in self._requests.values():
                if state.can_finish:
                    completed.append(state)
                elif not state.active_stage_ids and not state.pending_transfers:
                    missing = state.required_stage_ids - state.finished_stage_ids
                    raise RuntimeError(f"请求 {state.req_id} 缺少必要阶段的输入: {missing}")
            if len(completed) < len(self._requests) and not self.has_pending():
                raise RuntimeError("流水线已空闲，仍有请求缺少阶段结束信号")
            if self._messages is not None:
                self._messages.extend(OutputMessage(out.req_id, output=out) for out in emitted)
            for state in completed:
                self._terminate(state, RequestStatus.FINISHED)
            return emitted
        except Exception as error:
            # 已产生但未返回的事件不能丢失后继续执行，无法归因的共享计算错误也按整批处理。
            failed_ids = set()
            for stage in self.stages.values():
                if stage.failed_req_id in self._requests:
                    failed_ids.add(stage.failed_req_id)
                stage.failed_req_id = None
            if not failed_ids or emitted:
                failed_ids = set(self._requests)
            for req_id in failed_ids:
                self._stop(self._requests[req_id], RequestStatus.FAILED, error)
            raise

    def _step_stages(self, emitted: list[OmniOutput]) -> None:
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
                state = self._requests.get(stage_output.req_id)
                if state is None or stage_id in state.finished_stage_ids:
                    continue

                if stage_cfg.final_output:
                    emitted.append(self._to_omni_output(stage_output))

                for dst_id in self._downstream[stage_id]:
                    # 下游可能先命中生成长度上限，后续条件不能重新启动已结束的阶段。
                    if dst_id in state.finished_stage_ids:
                        if stage_output.finished:
                            self.processors[(stage_id, dst_id)].cleanup(state.req_id)
                        continue
                    proc = self.processors[(stage_id, dst_id)]
                    next_payloads = proc.process(
                        stage_output,
                        async_chunk=self.pipeline_config.async_chunk,
                    )
                    for next_payload in next_payloads:
                        if next_payload.req_id != state.req_id:
                            raise ValueError("阶段间转换必须保留请求 ID")
                        self.connector.put(stage_id, dst_id, next_payload)
                        state.pending_transfers += 1
                    if stage_output.finished:
                        proc.cleanup(stage_output.req_id)

                if stage_output.finished:
                    state.active_stage_ids.discard(stage_id)
                    state.finished_stage_ids.add(stage_id)

    def has_pending(self) -> bool:
        self._check_owner()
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
        self._check_owner()
        state = self._requests.get(req_id)
        if state is not None:
            self._stop(state, RequestStatus.ABORTED)

    def _stop(
        self, state: OrchestratorRequestState, status: RequestStatus, error: Exception | None = None
    ) -> None:
        """清理时尽量释放所有组件，执行异常优先于清理异常。"""
        req_id = state.req_id
        cleanup_error = None
        actions = [self.connector.drop_request]
        actions.extend(stage.abort for stage in self.stages.values())
        actions.extend(proc.cleanup for proc in self.processors.values())
        for action in actions:
            try:
                action(req_id)
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        state.active_stage_ids.clear()
        state.pending_transfers = 0
        if error is None and cleanup_error is not None:
            self._terminate(state, RequestStatus.FAILED, cleanup_error)
            raise cleanup_error
        self._terminate(state, status, error)
