# MiMo-7B MTP extension experiments

All three case studies use BF16, 2,048 prompt tokens, and 256 generated tokens per sequence. RAPID-LLM estimates latency and peak memory analytically for a single device. The depth and batch experiments use the course A100 80 GiB configuration. The hardware experiment uses scaled copies of that configuration.

Decode latency per token is expected decode wall time divided by 256. Aggregate decode throughput is `batch × 256 / decode_seconds`. Speedup is `T_ordinary / T_MTP` for the same workload and hardware. The memory capacity check uses the higher peak of prefill and decode. The simulator uses a representative output prefix for each batch and holds the conditional acceptance probability `p` fixed within each configuration. [Model assumptions](REPORT.md#model-assumptions)

## Case study 1 · Optimal speculation depth

Batch 32 uses each combination of `D ∈ {1, 2, 3, 4, 8}` and `p ∈ {0.6, 0.7, 0.8, 0.9}`, plus the matching ordinary decode baseline.

![Decode speedup versus speculation depth for the four acceptance rates](../../output/mtp_case_studies/case1_depth.png)

| Acceptance `p` | Fastest tested `D` | Decode ms/token | Speedup at fastest `D` | Speedup at `D=8` |
|---:|---:|---:|---:|---:|
| 0.6 | 2 | 11.68 | 1.66× | 1.11× |
| 0.7 | 3 | 10.30 | 1.88× | 1.44× |
| 0.8 | 4 | 8.80 | 2.20× | 1.94× |
| 0.9 | 8 | 7.06 | 2.74× | 2.74× |

The full-width round emits `1 + p + … + p^D` tokens in expectation. Adding one draft position contributes `p^(D+1)` expected tokens. That contribution shrinks geometrically, while the draft stage adds another sequential module and the verifier handles one more position. The round count is computed over the finite 256-token output, including shorter tail rounds.

At `p=0.6`, raising `D` from 2 to 8 reduces the expected number of verification rounds from 131.0 to 104.0. Across the output, draft cost rises from 1.23 to 3.87 ms/token and verification cost rises from 10.45 to 13.49 ms/token because each remaining pass is wider. At `p=0.8`, depths 3 and 4 are within 0.5% in simulated latency. At `p=0.9`, depth 8 is the fastest in the tested range. The experiment holds `p` fixed across depths and does not establish how acceptance varies with a trained checkpoint or beyond the tested range.

## Case study 2 · Batch size and the performance bottleneck

The sweep uses batches 1, 8, 16, 32, 64, and 128. At each batch it compares ordinary decode and MTP with `D=3` at `p ∈ {0.6, 0.8, 0.9}`. Memory-infeasible configurations retain their peak memory in the data, with empty performance metrics.

![Decode speedup and aggregate decode throughput versus batch size, with infeasible points marked OOM](../../output/mtp_case_studies/case2_batch.png)

| Batch | Speedup at `p=0.6` | Speedup at `p=0.8` | Speedup at `p=0.9` | Ordinary → MTP throughput at `p=0.8` (tok/s) | Ordinary → MTP peak memory (GiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.74× | 2.36× | 2.75× | 81 → 191 | 15.06 → 16.26 |
| 8 | 1.73× | 2.35× | 2.73× | 573 → 1,346 | 21.08 → 22.44 |
| 16 | 1.72× | 2.33× | 2.72× | 1,016 → 2,371 | 27.96 → 29.51 |
| 32 | 1.62× | 2.19× | 2.55× | 1,654 → 3,620 | 41.71 → 43.64 |
| 64 | 1.37× | 1.86× | 2.16× | 2,412 → 4,475 | 69.23 → 71.91 |
| 128 | Infeasible | Infeasible | Infeasible | — | 124.26 → 128.44 |

With `D=3` and `p=0.8`, each batch emits about 2.94 tokens per round per sequence. The round costs 1.24 ordinary decode steps at batch 1 and 1.58 at batch 64. Consequently, the relative speedup drops as batch size rises while aggregate throughput grows. Four-position verification amortizes weight and prefix KV reads across multiple outputs. As batch size grows, ordinary decode already reuses model weights across more sequences, and the four-position verifier must price more query, projection, and FFN work.

The bottleneck probe doubles HBM bandwidth or peak FLOPS separately at each feasible batch. It uses ordinary decode and MTP at `p=0.8`. Each sensitivity is the decode latency on the original device divided by decode latency with one resource doubled. Greater HBM sensitivity indicates greater exposure to off-chip traffic. Greater compute sensitivity indicates more exposure to arithmetic throughput. Both measure end-to-end decode sensitivity and include the effects of kernel selection, on-chip traffic, and launch overhead.

| Batch | Ordinary, 2× HBM | Ordinary, 2× FLOPS | MTP, 2× HBM | MTP, 2× FLOPS |
|---:|---:|---:|---:|---:|
| 1 | 1.37× | 1.00× | 1.42× | 1.00× |
| 8 | 1.40× | 1.00× | 1.44× | 1.00× |
| 16 | 1.42× | 1.00× | 1.47× | 1.00× |
| 32 | 1.44× | 1.00× | 1.24× | 1.03× |
| 64 | 1.48× | 1.00× | 1.26× | 1.15× |

Ordinary decode and MTP are bandwidth-dominated at small batch sizes on the nominal device. By batch 64, doubling FLOPS speeds up the MTP verification stage by 17% and the full MTP decode by 15%. Doubling HBM still gives a larger 26% gain for the full MTP decode at that batch, so both resources matter. Batch 128 exceeds capacity in all four batch-sweep configurations.

## Case study 3 · Hardware design space

The sweep pairs ordinary decode and MTP (`D=3`, `p=0.8`) at batches 1, 32, and 64 across all 16 combinations of HBM bandwidth and peak FLOPS in `{0.5×, 1×, 2×, 4×}`. The nominal configuration has 311.87 TFLOP/s and 1,986 GiB/s of HBM bandwidth, or 146.25 FLOP/byte. Relative compute-to-HBM ratios therefore range from `0.125×` to `8×` of nominal. We scale the FLOP rate per tensor core and HBM bandwidth. HBM capacity, clock, core count, kernel catalog, and on-chip bandwidths stay fixed. For the extended GEMM model we explicitly pin its shared-memory bandwidth to the nominal value, which the model otherwise derives from HBM bandwidth. The sweep models rate changes without an area or power budget.

![Speedup of MTP over ordinary decoding for each compute and HBM bandwidth pair](../../output/mtp_case_studies/case3_hardware.png)

![Absolute ordinary and MTP decode throughput versus normalized compute-to-HBM ratio](../../output/mtp_case_studies/case3_ratio.png)

| Batch | MTP speedup range across devices | HBM and FLOPS at best MTP throughput | Ordinary → MTP throughput on that device (tok/s) |
|---:|---:|---:|---:|
| 1 | 2.29×–2.51× | 4× HBM, all FLOPS settings | 133 → 333 |
| 32 | 1.31×–2.25× | 4× HBM, 2× or 4× FLOPS | 3,011 → 5,734 |
| 64 | 1.22×–2.20× | 4× HBM, 2× or 4× FLOPS | 4,612 → 7,955 |

At batch 1, all four FLOPS settings give the same decode throughput at a fixed HBM bandwidth. At batch 64 and 4× HBM, increasing FLOPS from 1× to 2× raises MTP throughput by about 25%, and throughput levels off at 4× FLOPS under this model.

At batch 64, the largest relative speedup is 2.20× at 0.5× HBM and 2× FLOPS, where MTP delivers 3,217 tok/s. The highest throughput is 7,955 tok/s at 4× HBM and 2× FLOPS, a speedup of 1.72× on that device. Even at the same normalized FLOPS-to-HBM ratio of 1×, scaling both rates from 1× to 2× increases MTP throughput from 4,475 to about 6,760 tok/s. The ratio describes the device balance. Absolute rates determine which device finishes the workload sooner.

## Reproduce

Run the sweep from the repository root with the project virtual environment active. Install Matplotlib to regenerate the figures.

```bash
python -m experiments.mtp.case_studies --workers 6
python -m pip install matplotlib
python -m experiments.mtp.plot_case_studies
```

The JSON marks which study uses each record. It contains 139 unique simulations after sharing matching configurations across studies, including eight additional sensitivity runs at batches 8 and 16. The runner stores each hardware YAML, model YAML, timing log, and memory capacity check in [the result directory](../../output/mtp_case_studies/). [Complete results](../../output/mtp_case_studies/results.json)
