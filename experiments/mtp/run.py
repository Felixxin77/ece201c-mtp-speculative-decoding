"""Run the ECE201C MTP evaluation on the course A100 configuration."""

import argparse
from contextlib import redirect_stdout
from itertools import product
import json
from pathlib import Path

import yaml

import config
from inference_timing import TimeCalculationLLMInference
from speculative_mtp import MTPConfig


ROOT = Path(__file__).resolve().parents[2]
HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL = ROOT / "configs/model-config/course_project/mimo_7b_inf.yaml"
PROMPT = 2048
BATCHES = (32, 64)
OUTPUTS = (128, 256)
ACCEPTANCE = (0.6, 0.8)
DRAFT_DEPTH = 3
# Vanilla MTP markers digitized from FastMTP Figure 3 on one A100.
# Each tuple contains draft depth, mean emitted tokens per verification, and tok/s.
PUBLIC_REFERENCE = ((0, 1.0, 81), (1, 1.73, 101), (2, 1.86, 105), (3, 1.87, 97))


def run_case(
    output_dir, batch, output, *, guesses=0, accept_prob=None, hardware_path=HARDWARE, verbose=True,
):
    name = f"b{batch}_o{output}_d{guesses}"
    if accept_prob is not None:
        name += f"_p{accept_prob:g}"
    case_dir = output_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)

    model = yaml.safe_load(MODEL.read_text(encoding="utf-8"))
    model["model_param"].update(
        global_batch_size=batch,
        seq_len=PROMPT + output,
        decode_len=output,
    )
    if guesses:
        model.setdefault("project_param", {})["mtp"] = {
            "guesses": guesses,
            "accept_prob": accept_prob,
        }
    model_path = case_dir / "model.yaml"
    model_path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")

    hardware = config.parse_config(str(hardware_path), config_type="hardware")
    model_config = config.parse_config(str(model_path), config_type="LLM")
    config.validate_configs(hardware, model_config)
    with (case_dir / "run.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        simulator = TimeCalculationLLMInference(
            hardware, model_config, "LLM", output_dir=str(case_dir)
        )
        timing = simulator.calc_total_inference_time()

    decode_seconds = float(timing["decode_time"])
    row = {
        "batch": batch,
        "prompt": PROMPT,
        "output": output,
        "guesses": guesses,
        "accept_prob": accept_prob,
        "prefill_seconds": float(timing["prefill_time"]),
        "decode_seconds": decode_seconds,
        "first_token_seconds": float(timing["time_to_first_token"]),
        "decode_ms_per_token": 1000 * decode_seconds / output,
        "decode_tokens_per_second": batch * output / decode_seconds,
        "peak_gib": float(simulator.memory_peak_gb),
        "fits_gpu": not simulator.memory_capacity_exceeded,
    }
    if guesses:
        row.update(timing["mtp"])
    if verbose:
        print(
            f"{name:24} {row['decode_ms_per_token']:8.3f} ms/token  {row['peak_gib']:6.3f} GiB",
            flush=True,
        )
    return row


def run_course_cases(output_dir, baseline_only):
    runs = []
    for batch, output in product(BATCHES, OUTPUTS):
        baseline = run_case(output_dir, batch, output)
        baseline["speedup"] = 1.0
        runs.append(baseline)
        if not baseline_only:
            for accept_prob in ACCEPTANCE:
                mtp = run_case(
                    output_dir, batch, output, guesses=DRAFT_DEPTH, accept_prob=accept_prob
                )
                mtp["speedup"] = baseline["decode_seconds"] / mtp["decode_seconds"]
                runs.append(mtp)
    return runs


def probability_for_yield(guesses, emitted_tokens):
    low, high = 0.0, 1.0
    for _ in range(48):
        mid = (low + high) / 2
        if MTPConfig(guesses, mid).tokens_per_round(guesses) < emitted_tokens:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def acceptance_study(runs):
    cases = {(row["batch"], row["output"], row["accept_prob"]): row for row in runs}
    study = []
    for batch in BATCHES:
        baseline = cases[batch, 128, None]
        mtp = cases[batch, 128, ACCEPTANCE[0]]
        baseline_step = baseline["first_token_seconds"] - baseline["prefill_seconds"]
        round_cost = mtp["first_round_seconds"]
        ratio = round_cost / baseline_step
        study.append({
            "batch": batch,
            "context": PROMPT,
            "guesses": DRAFT_DEPTH,
            "baseline_step_ms": 1000 * baseline_step,
            "mtp_round_ms": 1000 * round_cost,
            "break_even_probability": probability_for_yield(DRAFT_DEPTH, ratio),
        })
    return study


def run_public_check(output_dir):
    runs = []
    for guesses, paper_yield, paper_rate in PUBLIC_REFERENCE:
        accept_prob = probability_for_yield(guesses, paper_yield) if guesses else None
        row = run_case(output_dir, 1, 1024, guesses=guesses, accept_prob=accept_prob)
        row["paper_tokens_per_round"] = paper_yield
        row["paper_tokens_per_second"] = paper_rate
        runs.append(row)
    baseline = runs[0]
    for row in runs:
        row["speedup"] = baseline["decode_seconds"] / row["decode_seconds"]
        row["paper_speedup"] = row["paper_tokens_per_second"] / baseline["paper_tokens_per_second"]
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--public-check", action="store_true", help="Run the FastMTP Figure 3 comparison")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/mtp")
    args = parser.parse_args()
    results = {
        "hardware_config": HARDWARE.relative_to(ROOT).as_posix(),
        "base_model_config": MODEL.relative_to(ROOT).as_posix(),
    }
    if args.public_check:
        results["reference"] = "https://arxiv.org/html/2509.18362#S3.F3"
        results["runs"] = run_public_check(args.output_dir)
        path = args.output_dir / "public_check.json"
    else:
        runs = run_course_cases(args.output_dir, args.baseline_only)
        results["runs"] = runs
        if not args.baseline_only:
            results["acceptance_study"] = acceptance_study(runs)
        path = args.output_dir / "results.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results written to {path}")


if __name__ == "__main__":
    main()
