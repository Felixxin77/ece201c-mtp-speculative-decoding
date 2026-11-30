from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import config
from inference_timing import TimeCalculationLLMInference
from llm_util import estimate_inference_memory, process_decode_gemm_shapes
from speculative_mtp import MTPConfig


COURSE_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_verification_reuses_batch_and_keys_across_query_positions():
    ctx = SimpleNamespace(attention_type="gqa", use_moe=False)
    shapes = process_decode_gemm_shapes(
        ctx, 2, 10, 16, 4, 2, 32, 64, model_type="llama", query_tokens=4
    )
    assert shapes["qkv_proj"] == (8, 16, 32)
    assert shapes["attention_score"] == (4, 8, 4, 10)
    assert shapes["attention_output"] == (4, 8, 10, 4)
    assert shapes["linear"] == (8, 16, 64)


def test_round_visits_handle_rejection_and_the_output_limit():
    assert MTPConfig(3, 0.6).tokens_per_round(3) == pytest.approx(2.176)
    assert MTPConfig(3, 0.8).tokens_per_round(3) == pytest.approx(2.952)
    assert MTPConfig(3, 0.6).round_visits(3) == pytest.approx([1, 0.4, 0.4])
    assert MTPConfig(3, 0).round_visits(5) == [1, 1, 1, 1, 1]
    assert MTPConfig(3, 1).round_visits(5) == [1, 0, 0, 0, 1]


@pytest.mark.parametrize("params", [
    {"guesses": True, "accept_prob": 0.8},
    {"guesses": -1, "accept_prob": 0.8},
    {"guesses": 3},
    {"guesses": 3, "accept_prob": 1.1},
    {"guesses": 3, "accept_prob": float("nan")},
])
def test_mtp_rejects_invalid_inputs(params):
    with pytest.raises(ValueError, match="project_param.mtp"):
        MTPConfig.from_project_param({"mtp": params})


def test_mtp_calculates_end_to_end_cost_and_preserves_the_baseline(tmp_path):
    hardware = config.parse_config(
        str(COURSE_CONFIGS / "hardware-config/course_project/a100_80GB_1gpu.yaml"),
        config_type="hardware",
    )
    model = yaml.safe_load(
        (COURSE_CONFIGS / "model-config/course_project/mimo_7b_inf.yaml").read_text(encoding="utf-8")
    )
    model["model_param"].update(seq_len=21, decode_len=5, global_batch_size=2)
    model["inference_param"] = {"sample_every": 1}

    def simulate(name, params):
        if params is not None:
            model["project_param"] = {"mtp": params}
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(model), encoding="utf-8")
        parsed = config.parse_config(str(path), config_type="LLM")
        config.validate_configs(hardware, parsed)
        tc = TimeCalculationLLMInference(hardware, parsed, "LLM", output_dir=str(tmp_path / name))
        return tc.calc_total_inference_time(), tc.memory_peak_gb, parsed

    baseline, baseline_peak, _ = simulate("baseline", None)
    disabled, disabled_peak, _ = simulate("disabled", {"guesses": 0})
    assert disabled == baseline
    assert disabled_peak == baseline_peak

    active, active_peak, active_model = simulate("active", {"guesses": 3, "accept_prob": 1.0})
    mtp = active["mtp"]
    assert mtp["expected_rounds"] == 2
    assert mtp["draft_seconds"] > 0
    assert active["decode_time"] == mtp["draft_seconds"] + mtp["verify_seconds"]
    assert active["time_to_first_token"] == active["prefill_time"] + mtp["first_round_seconds"]
    assert active_peak > baseline_peak

    memory = estimate_inference_memory(
        hardware, active_model, output_dir=str(tmp_path / "memory_only")
    )
    assert memory["max_peak_gb"] == active_peak
