"""跨 Stage 数据面连接器（Connector）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict, deque

from nano_vllm_omni.payload import StagePayload


class BaseConnector(ABC):
    """相邻 Stage（from_stage -> to_stage）之间的数据传输抽象。"""

    @abstractmethod
    def put(self, from_stage: int, to_stage: int, payload: StagePayload) -> None:
        """向有向边 (from_stage, to_stage) 写入一个数据负载。"""

    @abstractmethod
    def get_all(self, from_stage: int, to_stage: int) -> list[StagePayload]:
        """取出并清空有向边 (from_stage, to_stage) 上所有待投递的数据负载。"""

    @abstractmethod
    def has_pending(self) -> bool:
        """判断任意一条边上是否还有未投递的数据负载。"""

    @abstractmethod
    def drop_request(self, req_id: str) -> None:
        """丢弃所有属于已取消请求（req_id）的排队数据。"""


class InProcessQueueConnector(BaseConnector):
    """单进程零拷贝连接器：通过内存队列直接传递 Tensor 引用。"""

    def __init__(self) -> None:
        self._queues: dict[tuple[int, int], deque[StagePayload]] = defaultdict(deque)

    def put(self, from_stage: int, to_stage: int, payload: StagePayload) -> None:
        self._queues[(from_stage, to_stage)].append(payload)

    def get_all(self, from_stage: int, to_stage: int) -> list[StagePayload]:
        q = self._queues.get((from_stage, to_stage))
        if not q:
            return []
        items = list(q)
        q.clear()
        return items

    def has_pending(self) -> bool:
        return any(len(q) > 0 for q in self._queues.values())

    def drop_request(self, req_id: str) -> None:
        for edge, q in self._queues.items():
            if q:
                self._queues[edge] = deque(p for p in q if p.req_id != req_id)
