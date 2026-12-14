import heapq
import itertools
from dataclasses import dataclass, field


@dataclass(order=True)
class _Queued:
    priority: tuple
    order: object = field(compare=False)


class OrderQueue:
    """Dispatch queue: tightest SLA first, then shortest ETA, then first come."""

    def __init__(self):
        self._heap: list[_Queued] = []
        self._counter = itertools.count()

    def enqueue(self, order, sla_minutes: int, eta_minutes: int) -> None:
        heapq.heappush(self._heap, _Queued((sla_minutes, eta_minutes, next(self._counter)), order))

    def pop(self):
        if not self._heap:
            raise IndexError("pop from empty queue")
        return heapq.heappop(self._heap).order

    def __len__(self):
        return len(self._heap)
