from dataclasses import dataclass
import random
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class ServiceRequest:
    request_id: int
    source: str
    cpu_required: int
    ram_required: int
    bandwidth_required: int
    max_latency: float
    duration: int
    service_type: str


SERVICE_PROFILES = {
    "ar": {
        "cpu": (2, 4),
        "ram": (2, 6),
        "bandwidth": (1, 3),
        "max_latency": (6, 12),
        "duration": (3, 7),
    },
    "vr": {
        "cpu": (3, 6),
        "ram": (4, 10),
        "bandwidth": (2, 5),
        "max_latency": (8, 14),
        "duration": (4, 8),
    },
    "analytics": {
        "cpu": (4, 10),
        "ram": (8, 20),
        "bandwidth": (1, 3),
        "max_latency": (15, 30),
        "duration": (5, 10),
    },
}


class ServiceGenerator:
    def __init__(self, source_nodes: Sequence[str], seed=None):
        if not source_nodes:
            raise ValueError("At least one service source node is required.")
        self.source_nodes = tuple(source_nodes)
        self.rng = random.Random(seed)

    def generate(self, num_requests: int) -> List[ServiceRequest]:
        if num_requests < 0:
            raise ValueError("num_requests must be non-negative.")
        return [self._generate_one(request_id) for request_id in range(num_requests)]

    def _generate_one(self, request_id: int) -> ServiceRequest:
        service_type = self.rng.choice(tuple(SERVICE_PROFILES))
        profile = SERVICE_PROFILES[service_type]
        return ServiceRequest(
            request_id=request_id,
            source=self.rng.choice(self.source_nodes),
            cpu_required=self.rng.randint(*profile["cpu"]),
            ram_required=self.rng.randint(*profile["ram"]),
            bandwidth_required=self.rng.randint(*profile["bandwidth"]),
            max_latency=float(self.rng.randint(*profile["max_latency"])),
            duration=self.rng.randint(*profile["duration"]),
            service_type=service_type,
        )


def clone_requests(requests: Iterable[ServiceRequest]) -> List[ServiceRequest]:
    """Return a materialized request list suitable for repeatable evaluations."""
    return list(requests)
