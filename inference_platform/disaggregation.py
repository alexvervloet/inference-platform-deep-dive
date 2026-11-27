"""Compare colocated, chunked, and disaggregated prefill/decode on one timeline.

Prefill processes the whole prompt and sets time to first token (TTFT). Decode
emits one token per iteration for every live sequence and sets inter-token latency
(ITL). When one worker does both, a long prefill sits inside a decode iteration and
every live stream waits for it. Chunked prefill caps the prompt tokens per
iteration, so the stall is bounded but the long prompt takes more iterations.
Disaggregation runs prefill and decode on separate worker pools and copies each
request's KV cache from the prefill worker to a decode worker.

Everything here is a simulation with fixture costs, not a benchmark. Time is in
integer microseconds so runs are exact and repeatable. The cost model is linear:
prefill costs a fixed time per prompt token, a decode iteration costs a base time
plus a time per live sequence, and a mixed iteration costs the sum of both parts.
Real kernels overlap mixed work, batch prefills, and contend for links in ways this
model leaves out. Prefill workers here also hold a finished KV cache for free while
it waits for a decode lane, and routing is plain round robin.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from inference_platform.memory import ModelMemory, kv_bytes_per_token


class ServingMode(str, Enum):
    COLOCATED = "colocated"
    CHUNKED = "chunked"
    DISAGGREGATED = "disaggregated"


@dataclass(frozen=True)
class GenRequest:
    identifier: str
    arrival_us: int
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class CostModel:
    """Simulated per-worker costs. Replace them with measurements from your stack."""

    prefill_us_per_token: int
    decode_base_us: int
    decode_us_per_sequence: int
    lanes_per_worker: int


@dataclass(frozen=True)
class Interconnect:
    """A simulated KV-transfer link between a prefill and a decode worker."""

    bytes_per_us: int
    setup_us: int = 0


@dataclass(frozen=True)
class Topology:
    """How many GPUs serve, and how disaggregation splits them.

    Colocated and chunked modes use every GPU as an identical replica. The
    disaggregated mode uses the declared prefill and decode pools, which must add up
    to the same GPU count so the comparison spends the same hardware.
    """

    gpus: int
    prefill_workers: int
    decode_workers: int
    chunk_tokens: int


@dataclass(frozen=True)
class RequestTimeline:
    identifier: str
    ttft_us: int
    token_times_us: tuple[int, ...]


@dataclass(frozen=True)
class ServingRun:
    mode: ServingMode
    timelines: tuple[RequestTimeline, ...]
    ttft_ms: dict[str, float]
    itl_ms: dict[str, float]
    kv_bytes_transferred: int
    makespan_ms: float
    output_tokens_per_second: float


PERCENTILES = (("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))


def simulate_serving(
    requests: tuple[GenRequest, ...],
    model: ModelMemory,
    costs: CostModel,
    topology: Topology,
    link: Interconnect,
    mode: ServingMode,
) -> ServingRun:
    """Run one serving mode over a workload and return its latency evidence.

    Requests go to workers round robin in arrival order, which keeps routing out of
    the comparison. Each worker repeats one loop: admit ready work into free lanes,
    run every live decode plus the prefill tokens the mode allows, advance the clock
    by the iteration cost, then stamp a token on every sequence that produced one.

    - Colocated runs at most one whole prompt per iteration.
    - Chunked runs at most `chunk_tokens` prompt tokens per iteration.
    - Disaggregated prefill workers run whole prompts with no decodes. A finished
      prompt waits for the decode worker's next iteration boundary with a free lane,
      because the KV cache needs somewhere to land. Then the copy crosses the link. The first token counts as
      delivered when the copy completes, and the request joins that decode worker's
      batch at its next iteration boundary.

    Inter-token latency pools every gap between consecutive tokens across all
    requests. Lesson 2's TPOT averages the gaps per request, which can hide one long
    stall inside an otherwise smooth stream.
    """

    _validate(requests, costs, topology, link)
    ordered = sorted(requests, key=lambda item: (item.arrival_us, item.identifier))
    bytes_per_token = kv_bytes_per_token(model)

    if mode is ServingMode.DISAGGREGATED:
        token_times, kv_bytes = _run_disaggregated(
            ordered, costs, topology, link, bytes_per_token
        )
    else:
        chunk = topology.chunk_tokens if mode is ServingMode.CHUNKED else None
        token_times = {}
        for index in range(topology.gpus):
            assigned = ordered[index :: topology.gpus]
            arrivals = [(item.arrival_us, item, None) for item in assigned]
            token_times.update(_run_worker(arrivals, costs, chunk))
        kv_bytes = 0

    timelines = tuple(
        RequestTimeline(
            item.identifier,
            token_times[item.identifier][0] - item.arrival_us,
            tuple(token_times[item.identifier]),
        )
        for item in sorted(requests, key=lambda item: item.identifier)
    )
    ttfts = [timeline.ttft_us for timeline in timelines]
    gaps = [
        later - earlier
        for timeline in timelines
        for earlier, later in zip(timeline.token_times_us, timeline.token_times_us[1:])
    ]
    first_arrival = min(item.arrival_us for item in requests)
    last_token = max(timeline.token_times_us[-1] for timeline in timelines)
    window_us = last_token - first_arrival
    output_tokens = sum(item.output_tokens for item in requests)
    return ServingRun(
        mode,
        timelines,
        _summary_ms(ttfts),
        _summary_ms(gaps) if gaps else {name: 0.0 for name, _ in PERCENTILES},
        kv_bytes,
        window_us / 1000,
        output_tokens * 1_000_000 / window_us,
    )


def transfer_us(prompt_tokens: int, bytes_per_token: int, link: Interconnect) -> int:
    """Time to copy one request's prompt KV cache across the link, rounded up."""

    return link.setup_us + math.ceil(prompt_tokens * bytes_per_token / link.bytes_per_us)


def _run_disaggregated(
    ordered: list[GenRequest],
    costs: CostModel,
    topology: Topology,
    link: Interconnect,
    bytes_per_token: int,
) -> tuple[dict[str, list[int]], int]:
    token_times: dict[str, list[int]] = {}
    handoffs: list[tuple[int, GenRequest]] = []
    kv_bytes = 0
    for index in range(topology.prefill_workers):
        clock = 0
        for item in ordered[index :: topology.prefill_workers]:
            clock = max(clock, item.arrival_us)
            clock += item.prompt_tokens * costs.prefill_us_per_token
            kv_bytes += item.prompt_tokens * bytes_per_token
            handoffs.append((clock, item))

    handoffs.sort(key=lambda pair: (pair[0], pair[1].identifier))
    for index in range(topology.decode_workers):
        arrivals = [
            (done, item, transfer_us(item.prompt_tokens, bytes_per_token, link))
            for done, item in handoffs[index :: topology.decode_workers]
        ]
        token_times.update(_run_worker(arrivals, costs, None))
    return token_times, kv_bytes


def _run_worker(
    arrivals: list[tuple[int, GenRequest, int | None]],
    costs: CostModel,
    chunk_tokens: int | None,
) -> dict[str, list[int]]:
    """Simulate one GPU's iteration loop.

    Each arrival is (ready time, request, transfer time). A transfer time of None
    means the request still needs prefill on this worker. Otherwise its prefill ran
    elsewhere: it reserves a lane, waits for its KV copy, and then only decodes.
    Lanes bound how many sequences may hold KV state on this worker at once,
    whether they are prefilling, receiving a copy, or decoding.
    """

    pending = sorted(arrivals, key=lambda entry: (entry[0], entry[1].identifier))
    waiting: list[tuple[GenRequest, int | None]] = []
    prefilling: list[list] = []  # [request, prompt tokens left]
    receiving: list[tuple[int, GenRequest]] = []  # (copy done, request)
    decoding: dict[str, int] = {}  # identifier -> output tokens left
    times: dict[str, list[int]] = {}
    clock = pending[0][0] if pending else 0

    while pending or waiting or prefilling or receiving or decoding:
        while pending and pending[0][0] <= clock:
            _, request, copy_us = pending.pop(0)
            waiting.append((request, copy_us))
        while waiting and (
            len(prefilling) + len(receiving) + len(decoding) < costs.lanes_per_worker
        ):
            request, copy_us = waiting.pop(0)
            if copy_us is None:
                prefilling.append([request, request.prompt_tokens])
            else:
                receiving.append((clock + copy_us, request))
        for done, request in tuple(receiving):
            if done <= clock:
                receiving.remove((done, request))
                times[request.identifier] = [done]
                if request.output_tokens > 1:
                    decoding[request.identifier] = request.output_tokens - 1
        if not prefilling and not decoding:
            next_events = [done for done, _ in receiving]
            if pending:
                next_events.append(pending[0][0])
            if next_events:
                clock = max(clock, min(next_events))
            continue

        budget = chunk_tokens
        scheduled: list[tuple[list, int]] = []
        for entry in prefilling:
            if chunk_tokens is None:
                scheduled.append((entry, entry[1]))
                break
            if budget <= 0:
                break
            take = min(entry[1], budget)
            scheduled.append((entry, take))
            budget -= take

        cost = sum(take for _, take in scheduled) * costs.prefill_us_per_token
        if decoding:
            cost += costs.decode_base_us + costs.decode_us_per_sequence * len(decoding)
        clock += cost

        for identifier in tuple(decoding):
            times[identifier].append(clock)
            decoding[identifier] -= 1
            if decoding[identifier] == 0:
                del decoding[identifier]
        for entry, take in scheduled:
            entry[1] -= take
            if entry[1] == 0:
                request = entry[0]
                prefilling.remove(entry)
                times[request.identifier] = [clock]
                if request.output_tokens > 1:
                    decoding[request.identifier] = request.output_tokens - 1
    return times


def _summary_ms(values_us: list[int]) -> dict[str, float]:
    ordered = sorted(values_us)
    summary = {}
    for name, percentile in PERCENTILES:
        # Nearest rank, the same definition lesson 2 uses for p95.
        rank = max(1, math.ceil(percentile * len(ordered)))
        summary[name] = ordered[rank - 1] / 1000
    return summary


def _validate(
    requests: tuple[GenRequest, ...],
    costs: CostModel,
    topology: Topology,
    link: Interconnect,
) -> None:
    if not requests:
        raise ValueError("at least one request is required")
    identifiers = [item.identifier for item in requests]
    if any(not identifier.strip() for identifier in identifiers):
        raise ValueError("request identifiers are required")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("request identifiers must be unique")
    if any(
        item.arrival_us < 0 or item.prompt_tokens <= 0 or item.output_tokens <= 0
        for item in requests
    ):
        raise ValueError("arrivals must be non-negative and token counts positive")
    if min(
        costs.prefill_us_per_token,
        costs.decode_base_us,
        costs.lanes_per_worker,
        link.bytes_per_us,
        topology.gpus,
        topology.prefill_workers,
        topology.decode_workers,
        topology.chunk_tokens,
    ) <= 0 or min(costs.decode_us_per_sequence, link.setup_us) < 0:
        raise ValueError("costs, link, and topology values must be positive")
    if topology.prefill_workers + topology.decode_workers != topology.gpus:
        raise ValueError("prefill and decode pools must spend the same GPU count")
