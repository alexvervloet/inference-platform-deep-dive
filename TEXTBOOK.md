# Chapter 22: The Memory-and-Queue Scheduler

An LLM server performs matrix operations. An inference platform decides which work may
reach those operations, where it runs, how requests share finite memory, when capacity
changes, and whether a new version deserves traffic. Those decisions determine the
experience users and operators actually receive.

## 22.1 The one big idea

> An inference platform is a memory-and-queue scheduler.

Autoregressive inference has two distinct phases. Prefill processes the prompt in
parallel and creates key/value state. Decode repeatedly consumes that state to produce
one next token. Prefill is compute-heavy and strongly affected by prompt length;
decode is repeatedly memory-bandwidth-sensitive and keeps KV state live. A mixed fleet
must schedule both without letting long prefills stall active streams or long outputs
occupy every sequence slot.

That leads to a control loop:

```text
workload -> admit/queue/shed -> batch -> execute -> timestamps/counters
    |              |             |          |              |
 forecast       KV budget      fairness   GPU topology   SLO + capacity evidence
    |                                                        |
    +---- capacity plan <- autoscale <- rollout gate <--------+
```

Every arrow is a measurable claim. The course keeps requirements, stimuli, decisions,
and the final grader separate so a missing case can't erase the requirement it was
supposed to prove.

## 22.2 Memory is the first scheduler

For a dense model, approximate weight storage as:

```text
weight bytes = parameter count × weight bits / 8
```

Then add the KV cache. For a conventional decoder layout, a useful planning bound per
live token is:

```text
KV bytes/token = 2 × layers × KV heads × head dimension × element bytes
```

The factor two represents keys and values. Multiply by live tokens across concurrent
requests and divide only by the KV sharding that the runtime actually uses. Grouped-
query attention reduces KV heads, quantized KV can reduce element bytes, and some
layouts replicate rather than shard state. Treat those as measured metadata, not
assumptions copied from weight parallelism.

Finally reserve runtime workspaces and allocator headroom:

```text
required/GPU = sharded weights + reserved KV/GPU + runtime overhead
usable/GPU   = physical VRAM × configured usable fraction
```

Weight fit is therefore necessary but insufficient. Context length, concurrency, and
output bounds can flip a model from fit to no-fit without changing one weight byte.
PagedAttention reduces fragmentation by managing KV in non-contiguous blocks; it doesn't
make KV free. Runtime-reported cache token capacity and an overload load test are
the evidence that should refine the arithmetic.

## 22.3 Measure the service users experience

Four metrics must not collapse into "latency":

- **TTFT**: arrival to first output token. Queueing and prefill dominate it.
- **TPOT**: average time between output tokens after the first. Decode scheduling and
  contention dominate it. Some systems call a related measure inter-token latency or
  time between tokens; define the exact calculation on your dashboard.
- **End-to-end latency**: arrival to completion. It depends heavily on output length.
- **Token throughput**: prompt or output tokens completed per wall-clock second across
  the fleet. It isn't the sum of per-request rates.

Request throughput alone hides workload size. A server handling ten short responses
per second may have less work than one generating a long response. Average latency
hides a harmed tail. Always retain prompt/output length, queue time, model revision,
priority, region, and cache/speculation state as dimensions with controlled cardinality.

The course uses nearest-rank p95 for deterministic fixtures. A production release
needs enough observations, comparable workload slices, confidence appropriate to the
risk, and histograms whose bucket boundaries preserve the SLO.

## 22.4 Continuous batching changes the scheduling unit

Traditional static batching groups requests and runs the group to completion. In
generation, members have different output lengths. A short member leaves a hole while
the longest member continues; newly arrived work waits even when a lane is idle.

Iteration-level or continuous batching revisits membership between token iterations.
Completed sequences leave and new work enters. That often raises utilization and cuts
head-of-line waiting, but the policy still matters:

- aggressive prefills can improve aggregate throughput while stalling active decode;
- decode priority protects TPOT but can starve new requests and hurt TTFT;
- chunked prefill can limit individual stalls;
- memory pressure can require preemption or recomputation; and
- priorities need starvation and tenant-fairness controls.

Lesson 3 intentionally holds execution cost constant to isolate membership. The
[Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) establishes the
iteration-level scheduling idea; production selection needs a workload replay against
the runtime and configuration you'll deploy.

## 22.5 Prefix caching is a correctness boundary

A shared prefix such as system instructions, a document, or few-shot examples can
reuse its prefill KV blocks. The performance opportunity is largest when prefixes are
long, stable, and repeated. The correctness key must include every input that changes
the activation:

- exact token ids and block boundaries;
- model and tokenizer revisions;
- adapter or fine-tune revision;
- relevant multimodal inputs and preprocessing versions; and
- tenant, ACL, or security domain when cached state reflects protected content.

A text hash is insufficient because tokenizer revisions can change token ids. A
caller-provided "same prefix" label isn't evidence. Cache lookup computes identity
from actual execution inputs and verifies the exact prefix. Invalidation, eviction,
and hit-rate metrics then become operational policy. A high hit rate isn't inherently
good if it crosses an authorization boundary.

## 22.6 Quantization trades several things at once

Reducing weight precision usually reduces weight storage. It may also improve memory
bandwidth or permit larger batches, but kernels, dequantization, hardware support,
activation precision, and workload shape determine performance. Weight quantization
doesn't automatically shrink KV cache.

A useful candidate record contains:

1. immutable model, quantization method, runtime, and hardware identity;
2. weight and total runtime memory under the target context/concurrency;
3. quality scores on protected tasks and slices;
4. TTFT, TPOT, throughput, errors, and warmup behavior; and
5. comparison with a measured baseline under equivalent load.

Use absolute quality floors and maximum regression together. A weak baseline shouldn't
authorize an unacceptable candidate, while an absolute floor alone can permit a
large regression. Passing permits a canary or staging test; it isn't direct promotion.
The current vLLM [quantization matrix](https://docs.vllm.ai/en/latest/features/quantization/)
also illustrates why format support must be checked against actual hardware.

## 22.7 Speculative decoding has to pay back its verification

A draft model proposes multiple tokens cheaply. The target model verifies them in one
parallel step that covers every draft position plus the position after the last one.
It accepts the matching prefix and supplies the first correction when they diverge, or
a bonus token from that extra position when the whole draft agrees. Correct speculative
sampling preserves the target distribution; it doesn't merely trust the smaller model.

That extra position is why speculation can win at all. A round of `k` drafts emits
between 1 and `k + 1` tokens, so a fully accepted round returns more tokens than it
proposed. Counting only the accepted drafts understates the technique.

For one simplified round:

```text
emitted tokens   = accepted draft tokens + 1
baseline cost    = emitted tokens × target cost/token
speculative cost = drafted tokens × draft cost/token + target verification cost
speedup          = baseline cost / speculative cost
```

Acceptance depends on the draft/target pair, sampling configuration, prompt domain,
and position. A poor draft pays for several proposals and a verification to emit one
token. A good draft can amortize verification across several emitted tokens. Measure
acceptance by position and end-to-end latency with batching enabled; a microbenchmark
that omits scheduler interaction is incomplete. See
[Leviathan et al.](https://arxiv.org/abs/2211.17192) for the exact-decoding method.

## 22.8 Parallelism dimensions solve different constraints

**Tensor parallelism (TP)** splits operations inside layers. It can make one layer fit
and reduce per-GPU weight memory, but requires frequent collectives. Keep TP inside a
high-bandwidth domain when possible.

**Pipeline parallelism (PP)** assigns layer ranges to stages. It can cross nodes and
avoid some fine-grained collectives, but stage imbalance and bubbles affect latency and
throughput. It's useful when a model exceeds one node or when intra-node links don't
favor TP.

**Data parallelism (DP)** duplicates complete model layouts. It scales independent
requests only after each replica already fits. It can't rescue a too-large replica.

**Expert parallelism (EP)** distributes MoE experts. Expert count, routing, active
experts, token imbalance, and all-to-all communication matter. Dense attention and MoE
expert layers may use different dimensions.

Start from fit, then topology, then demand:

1. Can a single GPU fit weights, KV target, and overhead?
2. If not, what TP width fits inside a fast-link group?
3. Does the model require PP across stages or nodes?
4. Does the runtime support the composition and divisibility?
5. How many complete layouts remain for DP?
6. For MoE, how are experts distributed and balanced?

The vLLM [parallel deployment guide](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)
documents supported compositions and recommends validating cache capacity and estimated
concurrency in runtime logs. The course planner is intentionally a smaller decision
model, not a replacement for runtime validation.

## 22.9 Admission happens before allocation

Overload is inevitable; uncontrolled overload is optional. Admission should reserve a
request's worst plausible footprint before external work:

- prompt plus maximum output/KV tokens;
- queue slot and deadline budget;
- tenant/priority quota;
- speculative or parallel expansion where relevant; and
- idempotency identity for retries.

The decision order matters. Reject a request that violates its own bound before
considering shared capacity. Reject work predicted to miss its deadline rather than
letting it expire after consuming resources. If live capacity is full, use a bounded
queue. When that's full, shed with a stable reason and retry guidance.

An atomic reservation prevents two requests from both seeing the last capacity and
claiming it. Rejection must leave counters unchanged, and replay must not double
reserve. Production policies may protect interactive or paid tiers, but must also
prevent starvation and abusive priority selection.

## 22.10 GPU-aware scheduling and fragmentation

"Two free GPUs" says little. A replica may require:

- enough free memory on every device;
- a supported dtype, quantization kernel, compute capability, or partition type;
- same-node or same-fabric locality for its TP group;
- compatible driver/runtime versions;
- failure-domain and anti-affinity constraints; and
- model residency to avoid a long cold load.

Placement is a constrained group decision. Picking individual GPUs greedily can leave
stranded fragments that can't host the next parallel replica. Packing a tight fit can
preserve larger groups; reusing resident weights can cut warmup. Those objectives can
conflict, so rank them explicitly and return the deciding facts.

A pure planner isn't an allocator. Recheck inventory and reserve the entire group
atomically. Coordinate pod/workload scheduling with node autoscaling: adding a pod doesn't
create an accelerator, and adding a node doesn't make warmed model capacity ready.

## 22.11 Autoscaling is a delayed control loop

Scale steady-state demand from tokens, not CPU:

```text
rate replicas  = ceil(arrival token rate / usable service rate per replica)
queue replicas = ceil(queued tokens / (service rate × drain window))
```

Use the appropriate mix of prompt and output work for the runtime; the lesson uses one
token rate to keep the loop visible. Clamp to fleet limits. Scale up after a short
cooldown, but scale down only after a full stabilization window. Otherwise cold loads
and transient lulls create oscillation.

Track at least three states: desired, warming, and ready. Warming capacity may prevent
launching duplicate replicas, but it can't serve the current queue. Readiness should
turn true only after model load, compilation/capture, cache initialization, and a
representative warmup request. Kubernetes HPA supports custom metrics and stabilization
behavior; node autoscaling is a separate loop with longer provisioning delay.

## 22.12 Rollouts are experiments with automatic exits

A safe sequence can be:

1. load the candidate with zero user traffic;
2. warm it and prove readiness;
3. shadow comparable requests for output/quality evidence;
4. canary a small, bounded user cohort;
5. expand through fixed gates; and
6. remove or retain the previous version only after rollback is proven.

Shadow output can't prove the serving path's user-facing latency or error behavior.
An unwarmed canary should hold rather than be mislabeled a regression. Once the sample
is mature, regressions in protected quality, TTFT, TPOT, throughput, or error rate
should remove traffic automatically.

Declare requirements before looking at candidate results. Compare like workload slices
and control for cache state, hardware, time, and load. Averages can't protect a tail
SLO. Preserve exact failure reasons so operators know whether to wait for warmup,
collect evidence, tune serving, or roll back the artifact.

## 22.13 Capacity and cost are scenario decisions

Capacity begins with workload classes, not one average RPS. For each class record
arrival rate, prompt/output distributions, service time, SLO tier, cache behavior,
regional/failure-domain needs, and burst scenario. The course uses means plus an
explicit burst multiplier to expose the arithmetic; production planning needs
distributions and replay.

Calculate prefill, decode, and concurrency requirements separately, discount measured
replica capacity by headroom, and take the largest. Add redundancy and maintenance
constraints appropriate to your failure model. If the required fleet exceeds cost or
quota, report the conflict. Don't shrink below safe capacity to make a spreadsheet
green.

Normalize cost carefully. Cost per million offered output tokens can compare scenarios,
but utilization, idle redundancy, input work, transfer, storage, control-plane nodes,
and discounts belong in total cost. Prices are volatile inputs; store quote source and
date rather than teaching a timeless dollar constant.

## 22.14 Prefill/decode disaggregation moves the stall, it doesn't delete it

Section 22.1 named the two phases. Prefill is compute-bound and sets TTFT. Decode is
memory-bandwidth-bound and sets inter-token latency (ITL). When one worker runs both,
a long prefill lands inside a decode iteration, and every live stream on that worker
waits for it. There are two standard responses.

**Chunked prefill** keeps both phases on one worker but caps the prompt tokens per
iteration. The worst decode stall becomes one chunk plus one decode step. The long
prompt now needs several iterations, so its own TTFT grows. vLLM enables chunked
prefill by default where it can, schedules pending decodes before prefills, and
documents the knob directly: a smaller `max_num_batched_tokens` gives better ITL,
and a larger one gives better TTFT
([vLLM optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/)).

**Disaggregation** runs prefill and decode on separate worker pools. A prefill worker
builds the prompt's KV cache, and the system copies that cache to a decode worker,
which streams the rest of the response. Decode iterations no longer contain prompt
work, so ITL stays flat. The price comes in three parts.

1. **The KV copy.** It is the same per-token formula as section 22.2, times prompt
   tokens:

   ```text
   KV bytes moved = 2 × layers × KV heads × head dim × element bytes × prompt tokens
   ```

   For the lesson 1 model, that is 128 KiB per token, so one 4,096-token prompt
   ships 512 MiB. The copy time adds to TTFT, and the link needs to carry it for
   every request.
2. **Split capacity.** With a fixed GPU count, the decode pool is smaller than a
   colocated fleet. The prefill GPUs' memory holds no decode streams. If the
   workload mix shifts toward short prompts and many streams, the decode pool
   saturates while the prefill pool idles.
3. **More moving parts.** Two pools to size and scale, a transfer layer to
   configure, a router that knows about both, and more failure modes.

Lesson 13 runs all three modes on the same two simulated GPUs. The decode worker
reserves a lane before a copy starts, the same reserve-before-work rule as lesson 8.
The simulated results:

| Workload | Best choice under the strict tier | What went wrong for the others |
|---|---|---|
| Long prompts, fast link | disaggregated | colocated stalls ITL p99 to 422.6 ms; chunked holds ITL p99 at 64.7 ms but adds about 90 ms of TTFT |
| Long prompts, slow link | none; chunked passes the standard tier | the 512 MiB copy adds about 430 ms per request, so disaggregated TTFT p95 reaches 854.6 ms |
| Short prompts, many streams | colocated or chunked | one decode GPU has half the lanes, so disaggregated TTFT p95 reaches 1,459.9 ms and throughput drops by a third |

Two honest readings follow. First, under the standard 100 ms ITL tier, chunked
prefill passes the long-prompt workloads without moving a byte. Disaggregation only
earns its parts when the ITL objective is strict enough that a bounded chunk stall
still breaks it. Second, the short-prompt loss isn't about the idea. It comes from a
1:1 pool ratio that doesn't match the mix. Pool sizing is a capacity decision, not a
setting you pick once.

Published analysis points the same way. Hadidi's
[Should You Split Decode?](https://arxiv.org/abs/2611.08299) (November 2026) models
P/D and a finer attention/FFN split across model families, accelerators, and fabrics.
Its abstract reports that prefill provisioning, decode memory bandwidth, links, and
pool granularity matter more than the split itself. NVIDIA's Dynamo guide says the
same in operational terms: disaggregation "is not automatically better", and for
small models, short prompts, low concurrency, or clusters without a fast KV-transfer
fabric, an aggregated deployment "is simpler and often faster"
([Dynamo disaggregated serving](https://docs.nvidia.com/dynamo/kubernetes/disaggregated-serving/overview)).
The vLLM docs add one more caution: disaggregated prefill does not improve
throughput. It lets you tune TTFT and tail ITL separately
([vLLM disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)).

Where it lives, as of November 2026:

- **vLLM** supports disaggregated prefill through KV connectors such as NIXL,
  LMCache, and Mooncake. Its docs still label the feature experimental and subject
  to change ([docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/)).
- **SGLang** documents PD disaggregation with no experimental label, and supports
  Mooncake and NIXL as transfer engines. Its stated motivation is the one above: prefill batches
  interrupting decode batches
  ([docs](https://docs.sglang.io/advanced_features/pd_disaggregation.html)).
- **NVIDIA Dynamo** runs separate prefill and decode worker pools, moves the KV cache
  with its NIXL transfer layer, and ships disaggregated examples for vLLM, SGLang,
  and TensorRT-LLM backends
  ([docs](https://docs.nvidia.com/dynamo/kubernetes/disaggregated-serving/overview)).
- **llm-d** is a Kubernetes-native serving stack with P/D disaggregation and a router
  that scores endpoints on KV-cache locality and load. Its default saturation filter
  drops endpoints with a waiting queue of 5 or more, or KV-cache utilization of 0.8
  or more. It supports vLLM, SGLang, and TensorRT-LLM model servers
  ([llm-d architecture](https://llm-d.ai/docs/architecture),
  [router architecture](https://github.com/llm-d/llm-d-router/blob/main/docs/architecture.md)).

These projects move fast. Check the current docs before you rely on a flag, a
default, or a support claim.

## 22.15 The capstone evidence contract

`hands_on/plan_fleet.py` declares two required workload classes and eight control
claims separately from all model, inventory, benchmark, and canary inputs. It adds
evidence only when real decision outputs satisfy those claims. The report retains both
the decision structure and a human-readable reason.

The anti-vacuity tests prove four properties:

- deleting a workload removes evidence but not its requirement;
- insufficient inventory prevents placement evidence;
- a TPOT regression removes canary evidence; and
- bypassing oversized-request shedding fails even though the rest of the plan passes.

This is still a teaching release gate. In production, sign input snapshots and output
evidence, test evaluator failures, require freshness, bind reports to immutable artifact
and configuration revisions, and execute rollback against real traffic infrastructure.

## 22.16 Senior review questions

Before approving an inference design, ask:

1. Which memory term grows with live tokens, and who reserves it?
2. Which workload slice binds TTFT, TPOT, throughput, and concurrency?
3. Can the scheduler admit new prefills without starving active decodes?
4. What exact inputs scope prefix reuse?
5. Which measured evidence enables quantization or speculation?
6. Which parallel collective crosses which physical link?
7. What happens when both KV capacity and the queue are full?
8. Can placement atomically reserve a complete eligible topology?
9. Which replicas are desired, warming, and truly ready?
10. What independent observation automatically rolls a canary back?
11. Which burst and failure scenario sets capacity?
12. Does a bounded chunk stall already meet the ITL objective, or does the KV copy
    have to pay for itself?
13. Which conclusions came from measurements, and which remain assumptions?

If the answer is only a framework name, GPU count, or average benchmark, the platform
decision hasn't yet been made.
