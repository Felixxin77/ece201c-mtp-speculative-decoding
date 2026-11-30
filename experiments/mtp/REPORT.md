# ECE 201C Project 4 · MTP speculative decoding

The experiment uses the RAPID-LLM `course` branch at `ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c` as its baseline. All required runs simulate MiMo-7B on one A100 80 GB in BF16 with 2,048 prompt tokens. The analytical simulator runs on the CPU. [Course requirements](../../PROJECTS.md)

## Required evaluation

Decode latency is the expected elapsed decode time divided by the output length per sequence. Speedup is the ratio to ordinary decoding for the same batch and output length. Peak memory is the maximum over prefill and decode across the whole batch.

| Batch | Output tokens | Ordinary ms/token | MTP ms/token at p = 0.6 | MTP ms/token at p = 0.8 | Peak memory in GiB, ordinary → MTP |
|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 19.19 | 11.90 (1.61×) | 8.79 (2.18×) | 41.71 → 43.64 |
| 32 | 256 | 19.35 | 11.98 (1.62×) | 8.84 (2.19×) | 41.71 → 43.64 |
| 64 | 128 | 26.23 | 19.20 (1.37×) | 14.19 (1.85×) | 69.23 → 71.91 |
| 64 | 256 | 26.54 | 19.38 (1.37×) | 14.30 (1.86×) | 69.23 → 71.91 |

The memory replay placed the peak in prefill for each required run. Three MTP transformer layers and their projections add about 1.18 GiB of weights. Their prefill KV caches add 0.75 GiB at batch 32 and 1.50 GiB at batch 64. At batch 64 with 128 output tokens and p = 0.8, including prefill changes the modeled speedup from 1.85× for decode to 1.16× for the complete request.

## Acceptance probability at break-even

At the first decode round with three guesses, a useful local approximation divides the round latency by `1 + p + p² + p³`. The break-even probability solves `1 + p + p² + p³ = T_round / T_ordinary` using the timings at the 2,048-token prefix.

| Batch | Ordinary step in ms | MTP round in ms | Break-even p |
|---:|---:|---:|---:|
| 32 | 19.04 | 25.64 | 0.261 |
| 64 | 25.93 | 41.36 | 0.387 |

![Modeled first-round speedup as a function of draft acceptance probability](acceptance_sweep.png)

The larger batch raises the cost of the four-position verification pass relative to its ordinary decode step. It therefore needs a higher acceptance probability to pay for the round.

## Comparison with public A100 measurements

I digitized the vanilla MTP markers for draft depths 0–3 from FastMTP Figure 3. I matched each published acceptance length with one effective probability `p` and compared the predicted throughput with the separately plotted measurement. The simulation uses batch 1, a fixed 2,048-token prompt, and a 1,024-token output. The paper ran SGLang and gives a maximum output length of 1,024, with exact prompt lengths and the A100 memory variant unspecified. [FastMTP Figure 3](https://arxiv.org/pdf/2509.18362#page=7)

| Guesses | Figure 3 tokens/round | Effective p | Simulation tok/s | Figure 3 tok/s | Simulation speedup | Figure 3 speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | — | 80.6 | ≈81 | 1.00× | ≈1.00× |
| 1 | 1.73 | 0.730 | 128.8 | ≈101 | 1.60× | ≈1.25× |
| 2 | 1.86 | 0.554 | 128.8 | ≈105 | 1.60× | ≈1.30× |
| 3 | 1.87 | 0.498 | 121.0 | ≈97 | 1.50× | ≈1.20× |

The ordinary decode rate agrees within 1%. The simulator predicts a nearly flat gain from one to two guesses and a drop at three, while the paper measures its vanilla MTP peak at two. Relative to the paper's speedups, the simulated MTP speedups are approximately 23%–28% high. The experiment uses the course's three-module draft architecture and the paper measures recursive drafting in SGLang, so this comparison gives a check on the predicted trend and the scale of error.

## Model assumptions

- Each round prices the guesses sequentially. Each module uses one dense transformer layer, a `2H → H` projection and the shared output head. The verifier uses a single full-model forward pass over up to `D + 1` positions. The existing decode kernels price rectangular attention over a shared KV sequence.
- The acceptance probability is conditional on the preceding guesses passing. The schedule caps the draft depth at the remaining output positions and integrates expected round visits. All sequences use one representative prefix length for each batch, and the cost of full-width rounds is interpolated over the sampled prefix lengths.
- Memory includes each module's weights and full-context KV cache. The model assumes draft caches are ready for each round. Verification workspace is sized at the maximum query width and sequence length. The shared embedding and output head use the base model's weight allocation.
- The original single-token path is the reference and its four required runs match numerically. Its LM-head GEMM uses the course's timing convention. The active MTP path prices one batched head GEMM over the current query positions.

## Reproduce

Activate the Python 3.12 environment from the [repository setup](../../README.md#setup-python-312)
and run these commands from the repository root.

```bash
python -m experiments.mtp.run
python -m experiments.mtp.run --public-check --output-dir output/mtp_public
python -m pytest -q
```

The runner generates a model YAML and log for each case. To enable the model on a single run, add this block to a copy of the MiMo model YAML and pass it to `run_perf.py` with the course A100 hardware YAML.

```yaml
project_param:
  mtp:
    guesses: 3
    accept_prob: 0.8
```

[Required runs and acceptance study](../../output/mtp/results.json) · [Original baseline snapshot](../../output/mtp_original/results.json) · [Public comparison data](../../output/mtp_public/public_check.json)

[Extension experiments on speculation depth, batch size, and hardware](CASE_STUDIES.md)
