"""Simulate the speculation depth, batch size, and hardware sweeps for MiMo-7B."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import yaml

import config
from experiments.mtp.run import DRAFT_DEPTH, HARDWARE, MODEL, PROMPT, ROOT, run_case
from extended_timing import create as create_gemm_backend
from speculative_mtp import MTPConfig


OUTPUT = 256
DEFAULT_OUTPUT_DIR = ROOT / "output/mtp_case_studies"
HARDWARE_SCALES = (0.5, 1.0, 2.0, 4.0)
BATCH_SIZES = (1, 8, 16, 32, 64, 128)


@dataclass(frozen=True)
class Case:
    batch: int
    guesses: int = 0
    accept_prob: float | None = None
    hbm_scale: float = 1.0
    compute_scale: float = 1.0

    @property
    def hardware_scales(self):
        return self.hbm_scale, self.compute_scale


def study_cases():
    paired_modes = ((0, None), (DRAFT_DEPTH, 0.8))
    return {
        "depth": [Case(32)] + [
            Case(32, depth, p)
            for depth, p in product((1, 2, 3, 4, 8), (0.6, 0.7, 0.8, 0.9))
        ],
        "batch": [
            Case(batch, depth, p)
            for batch, (depth, p) in product(
                BATCH_SIZES, ((0, None), (DRAFT_DEPTH, 0.6), (DRAFT_DEPTH, 0.8), (DRAFT_DEPTH, 0.9))
            )
        ],
        "hardware": [
            Case(batch, depth, p, hbm, compute)
            for hbm, compute, batch, (depth, p) in product(
                HARDWARE_SCALES, HARDWARE_SCALES, (1, 32, 64), paired_modes
            )
        ],
        "bottleneck": [
            Case(batch, depth, p, hbm, compute)
            for batch, (hbm, compute), (depth, p) in product(
                BATCH_SIZES[:-1], ((1.0, 1.0), (2.0, 1.0), (1.0, 2.0)), paired_modes
            )
        ],
    }


def write_hardware_configs(output_dir):
    nominal = config.parse_config(str(HARDWARE), config_type="hardware")
    gpu = create_gemm_backend(nominal)._gpu
    base_yaml = HARDWARE.read_text(encoding="utf-8")
    hardware_paths = {}
    for hbm, compute in product(HARDWARE_SCALES, repeat=2):
        hardware = yaml.safe_load(base_yaml)
        tech = hardware["tech_param"]
        tech["DRAM"]["bandwidth"] = gpu.hbm_bandwidth_bytes_per_s * hbm
        tech["core"]["nominal_flop_rate_per_mcu"] *= compute
        tech["SRAM-L1"]["gemm_bandwidth"] = gpu.shared_memory_bandwidth
        path = output_dir / f"hbm{hbm:g}_compute{compute:g}" / "hardware.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(hardware, sort_keys=False), encoding="utf-8")
        hardware_paths[hbm, compute] = path

    return hardware_paths, {
        "config": HARDWARE.relative_to(ROOT).as_posix(),
        "peak_flops_per_second": gpu.tensor_flops_per_s,
        "hbm_bytes_per_second": gpu.hbm_bandwidth_bytes_per_s,
        "gemm_shared_memory_bytes_per_second": gpu.shared_memory_bandwidth,
        "memory_capacity_gib": gpu.hbm_size_bytes / 1024**3,
    }


def simulate(case, hardware_path):
    row = run_case(
        hardware_path.parent, case.batch, OUTPUT, guesses=case.guesses,
        accept_prob=case.accept_prob, hardware_path=hardware_path, verbose=False,
    )
    if row["fits_gpu"]:
        status = f"{row['decode_ms_per_token']:7.2f} ms/token"
        if case.guesses:
            mtp = MTPConfig(case.guesses, case.accept_prob)
            row["full_round_tokens"] = mtp.tokens_per_round(case.guesses)
    else:
        status = "infeasible"
        for field in row.keys() - {"batch", "prompt", "output", "guesses", "accept_prob", "peak_gib", "fits_gpu"}:
            row[field] = None
    print(
        f"{hardware_path.parent.name:20} B={case.batch:<3} D={case.guesses} p={case.accept_prob!s:4}"
        f" {status:>17} {row['peak_gib']:7.2f} GiB",
        flush=True,
    )
    return row


def run_studies(output_dir, workers):
    studies = study_cases()
    tags = {}
    for name, cases in studies.items():
        for case in cases:
            tags.setdefault(case, []).append(name)
    hardware_paths, nominal = write_hardware_configs(output_dir)
    paths = [hardware_paths[case.hardware_scales] for case in tags]
    if workers == 1:
        by_case = dict(zip(tags, map(simulate, tags, paths), strict=True))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            by_case = dict(zip(tags, executor.map(simulate, tags, paths), strict=True))

    for case, row in by_case.items():
        baseline = by_case[Case(case.batch, hbm_scale=case.hbm_scale, compute_scale=case.compute_scale)]
        flops = nominal["peak_flops_per_second"] * case.compute_scale
        bandwidth = nominal["hbm_bytes_per_second"] * case.hbm_scale
        fits_pair = baseline["fits_gpu"] and row["fits_gpu"]
        row.update(
            studies=tags[case],
            hbm_scale=case.hbm_scale,
            compute_scale=case.compute_scale,
            peak_flops_per_second=flops,
            hbm_bytes_per_second=bandwidth,
            compute_to_hbm_flop_per_byte=flops / bandwidth,
            speedup=baseline["decode_seconds"] / row["decode_seconds"] if fits_pair else None,
        )
    return {
        "model_config": MODEL.relative_to(ROOT).as_posix(),
        "prompt": PROMPT,
        "output": OUTPUT,
        "nominal_hardware": nominal,
        "study_counts": {name: len(cases) for name, cases in studies.items()},
        "runs": list(by_case.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent CPU simulator processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    results = run_studies(args.output_dir, args.workers)
    path = args.output_dir / "results.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(results['runs'])} unique configurations written to {path}")


if __name__ == "__main__":
    main()
