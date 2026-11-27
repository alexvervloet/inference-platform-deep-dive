from __future__ import annotations

from dataclasses import replace
import unittest

from inference_platform.disaggregation import (
    CostModel,
    GenRequest,
    Interconnect,
    ServingMode,
    Topology,
    simulate_serving,
    transfer_us,
)
from inference_platform.memory import ModelMemory, kv_bytes_per_token


# The same simulated fixtures as examples/13_disaggregation.py.
MODEL = ModelMemory(7_000_000_000, 4, 32, 8, 128)
COSTS = CostModel(
    prefill_us_per_token=100,
    decode_base_us=12_000,
    decode_us_per_sequence=500,
    lanes_per_worker=16,
)
TOPOLOGY = Topology(gpus=2, prefill_workers=1, decode_workers=1, chunk_tokens=512)
FAST = Interconnect(bytes_per_us=50_000, setup_us=2_000)
SLOW = Interconnect(bytes_per_us=1_250, setup_us=2_000)


def _requests(prefix: str, count: int, every_ms: int, prompt: int, output: int):
    return tuple(
        GenRequest(f"{prefix}-{index:02d}", index * every_ms * 1000, prompt, output)
        for index in range(count)
    )


LONG = _requests("rag", 12, 500, 4096, 128)
SHORT = _requests("chat", 30, 30, 256, 96)


def _run(workload, mode, link=FAST, costs=COSTS, topology=TOPOLOGY):
    return simulate_serving(workload, MODEL, costs, topology, link, mode)


class KvTransferArithmeticTests(unittest.TestCase):
    def test_kv_bytes_per_token_matches_the_lesson_1_formula(self) -> None:
        # 2 (K and V) x 32 layers x 8 KV heads x 128 dims x 2 bytes.
        self.assertEqual(kv_bytes_per_token(MODEL), 2 * 32 * 8 * 128 * 2)
        self.assertEqual(kv_bytes_per_token(MODEL), 131_072)

    def test_one_long_prompt_ships_half_a_gib(self) -> None:
        self.assertEqual(4096 * kv_bytes_per_token(MODEL), 512 * 2**20)

    def test_transfer_time_rounds_up_and_includes_setup(self) -> None:
        self.assertEqual(transfer_us(4096, 131_072, FAST), 2_000 + 10_738)
        self.assertEqual(transfer_us(4096, 131_072, SLOW), 2_000 + 429_497)

    def test_only_disaggregation_moves_kv_bytes(self) -> None:
        self.assertEqual(_run(LONG, ServingMode.COLOCATED).kv_bytes_transferred, 0)
        self.assertEqual(_run(LONG, ServingMode.CHUNKED).kv_bytes_transferred, 0)
        self.assertEqual(
            _run(LONG, ServingMode.DISAGGREGATED).kv_bytes_transferred,
            12 * 4096 * 131_072,
        )
        self.assertEqual(
            _run(SHORT, ServingMode.DISAGGREGATED).kv_bytes_transferred,
            30 * 256 * 131_072,
        )


class LongPromptFastLinkTests(unittest.TestCase):
    def test_colocated_prefill_stalls_running_decodes_in_the_tail(self) -> None:
        run = _run(LONG, ServingMode.COLOCATED)
        self.assertEqual(run.itl_ms["p95"], 13.5)
        self.assertEqual(run.itl_ms["p99"], 422.6)
        self.assertEqual(run.ttft_ms["p95"], 431.7)

    def test_chunked_prefill_bounds_the_stall_and_pays_in_ttft(self) -> None:
        colocated = _run(LONG, ServingMode.COLOCATED)
        chunked = _run(LONG, ServingMode.CHUNKED)
        self.assertEqual(chunked.itl_ms["max"], 64.7)
        self.assertEqual(chunked.ttft_ms["p95"], 522.1)
        self.assertLess(chunked.itl_ms["max"], colocated.itl_ms["max"])
        self.assertGreater(chunked.ttft_ms["p95"], colocated.ttft_ms["p95"])

    def test_chunk_stall_never_exceeds_one_chunk_plus_a_full_decode_step(self) -> None:
        bound_us = (
            TOPOLOGY.chunk_tokens * COSTS.prefill_us_per_token
            + COSTS.decode_base_us
            + COSTS.decode_us_per_sequence * COSTS.lanes_per_worker
        )
        for workload in (LONG, SHORT):
            with self.subTest(workload=workload[0].identifier):
                run = _run(workload, ServingMode.CHUNKED)
                self.assertLessEqual(run.itl_ms["max"], bound_us / 1000)

    def test_disaggregation_flattens_itl_at_a_small_ttft_cost(self) -> None:
        run = _run(LONG, ServingMode.DISAGGREGATED)
        self.assertEqual(run.itl_ms["p99"], 14.0)
        self.assertAlmostEqual(run.ttft_ms["p95"], 435.576)
        self.assertLess(run.ttft_ms["p95"], _run(LONG, ServingMode.CHUNKED).ttft_ms["p95"])


class DisaggregationLosesTests(unittest.TestCase):
    def test_a_slow_link_turns_the_kv_copy_into_ttft(self) -> None:
        disaggregated = _run(LONG, ServingMode.DISAGGREGATED, link=SLOW)
        chunked = _run(LONG, ServingMode.CHUNKED, link=SLOW)
        self.assertAlmostEqual(disaggregated.ttft_ms["p95"], 854.594)
        self.assertGreater(disaggregated.ttft_ms["p95"], 600)
        self.assertLess(chunked.ttft_ms["p95"], 600)
        self.assertLess(chunked.itl_ms["p99"], 100)

    def test_link_speed_does_not_change_colocated_or_chunked_results(self) -> None:
        for mode in (ServingMode.COLOCATED, ServingMode.CHUNKED):
            with self.subTest(mode=mode):
                self.assertEqual(_run(LONG, mode, FAST), _run(LONG, mode, SLOW))

    def test_short_prompts_starve_a_half_sized_decode_pool(self) -> None:
        colocated = _run(SHORT, ServingMode.COLOCATED)
        disaggregated = _run(SHORT, ServingMode.DISAGGREGATED)
        self.assertEqual(colocated.ttft_ms["p95"], 51.9)
        self.assertEqual(colocated.itl_ms["p99"], 44.1)
        self.assertAlmostEqual(disaggregated.ttft_ms["p95"], 1459.944)
        self.assertLess(
            disaggregated.output_tokens_per_second, colocated.output_tokens_per_second
        )

    def test_the_short_prompt_loss_comes_from_decode_lanes_not_a_label(self) -> None:
        roomy = replace(COSTS, lanes_per_worker=64)
        run = _run(SHORT, ServingMode.DISAGGREGATED, costs=roomy)
        self.assertLess(run.ttft_ms["p95"], 100)

    def test_short_prompts_fit_in_one_chunk_so_chunking_changes_nothing(self) -> None:
        self.assertEqual(
            _run(SHORT, ServingMode.COLOCATED).itl_ms,
            _run(SHORT, ServingMode.CHUNKED).itl_ms,
        )


class SimulatorContractTests(unittest.TestCase):
    def test_runs_are_deterministic(self) -> None:
        for mode in ServingMode:
            with self.subTest(mode=mode):
                self.assertEqual(_run(LONG, mode), _run(LONG, mode))

    def test_every_request_emits_exactly_its_output_tokens(self) -> None:
        expected = {item.identifier: item.output_tokens for item in LONG + SHORT}
        for workload in (LONG, SHORT):
            for mode in ServingMode:
                with self.subTest(workload=workload[0].identifier, mode=mode):
                    for timeline in _run(workload, mode).timelines:
                        self.assertEqual(
                            len(timeline.token_times_us), expected[timeline.identifier]
                        )

    def test_single_token_outputs_have_no_gaps(self) -> None:
        workload = (GenRequest("one", 0, 64, 1), GenRequest("two", 0, 64, 1))
        for mode in ServingMode:
            with self.subTest(mode=mode):
                run = _run(workload, mode)
                self.assertEqual(run.itl_ms["max"], 0.0)

    def test_pools_must_spend_the_same_gpu_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "same GPU count"):
            _run(LONG, ServingMode.DISAGGREGATED, topology=replace(TOPOLOGY, gpus=3))

    def test_rejects_duplicate_identifiers(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            _run(
                (GenRequest("same", 0, 8, 2), GenRequest("same", 1, 8, 2)),
                ServingMode.COLOCATED,
            )


if __name__ == "__main__":
    unittest.main()
