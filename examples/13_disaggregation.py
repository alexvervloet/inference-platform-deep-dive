"""Lesson 13: split prefill from decode only when the latency SLO pays for the copy.

All numbers below are simulated from fixture costs. They show how the decision
moves, not how fast any real GPU, runtime, or network is.
"""

from inference_platform.disaggregation import (
    CostModel,
    GenRequest,
    Interconnect,
    ServingMode,
    Topology,
    simulate_serving,
)
from inference_platform.memory import ModelMemory, kv_bytes_per_token


# The lesson 1 model: 2 x 32 layers x 8 KV heads x 128 dims x 2 bytes per token.
MODEL = ModelMemory(
    parameters=7_000_000_000,
    weight_bits=4,
    layers=32,
    kv_heads=8,
    head_dim=128,
)
COSTS = CostModel(
    prefill_us_per_token=100,  # compute-bound: a 4,096-token prompt costs 409.6 ms
    decode_base_us=12_000,  # memory-bound: one pass over the weights per iteration
    decode_us_per_sequence=500,
    lanes_per_worker=16,
)
# Two GPUs either way: two colocated replicas, or one prefill plus one decode worker.
TOPOLOGY = Topology(gpus=2, prefill_workers=1, decode_workers=1, chunk_tokens=512)
FAST_LINK = Interconnect(bytes_per_us=50_000, setup_us=2_000)  # 50 GB/s
SLOW_LINK = Interconnect(bytes_per_us=1_250, setup_us=2_000)  # 1.25 GB/s, 10 Gb/s

TTFT_P95_SLO_MS = 600
ITL_P99_SLO_MS = {"strict": 50, "standard": 100}


def requests(prefix: str, count: int, every_ms: int, prompt: int, output: int):
    return tuple(
        GenRequest(f"{prefix}-{index:02d}", index * every_ms * 1000, prompt, output)
        for index in range(count)
    )


SCENARIOS = (
    ("long prompts, fast link", requests("rag", 12, 500, 4096, 128), FAST_LINK),
    ("long prompts, slow link", requests("rag", 12, 500, 4096, 128), SLOW_LINK),
    ("short prompts, many streams", requests("chat", 30, 30, 256, 96), FAST_LINK),
)


per_token = kv_bytes_per_token(MODEL)
print(f"KV per token: {per_token:,} bytes ({per_token // 1024} KiB)")
print(f"KV for one 4,096-token prompt: {4096 * per_token / 2**20:.0f} MiB\n")

for title, workload, link in SCENARIOS:
    print(f"== {title} (simulated) ==")
    print(
        f"{'mode':<14}{'TTFT p50':>9}{'p95':>8}{'ITL p50':>9}{'p99':>8}{'max':>8}"
        f"{'KV sent':>10}{'tok/s':>7}  meets SLO"
    )
    for mode in ServingMode:
        run = simulate_serving(workload, MODEL, COSTS, TOPOLOGY, link, mode)
        tiers = [
            tier
            for tier, itl_slo in ITL_P99_SLO_MS.items()
            if run.ttft_ms["p95"] <= TTFT_P95_SLO_MS and run.itl_ms["p99"] <= itl_slo
        ]
        print(
            f"{mode.value:<14}{run.ttft_ms['p50']:>9.1f}{run.ttft_ms['p95']:>8.1f}"
            f"{run.itl_ms['p50']:>9.1f}{run.itl_ms['p99']:>8.1f}{run.itl_ms['max']:>8.1f}"
            f"{run.kv_bytes_transferred / 2**30:>6.2f} GiB{run.output_tokens_per_second:>7.0f}"
            f"  {', '.join(tiers) or 'none'}"
        )
    print()

print(
    f"SLO tiers: TTFT p95 <= {TTFT_P95_SLO_MS} ms, and ITL p99 <= "
    + " or ".join(f"{ms} ms ({tier})" for tier, ms in ITL_P99_SLO_MS.items())
)
print("Times are milliseconds. ITL pools every gap between consecutive tokens.")
