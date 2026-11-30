"""Render figures from the MiMo-7B case study results JSON."""

import argparse
from itertools import product
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output/mtp_case_studies"
ACCEPTANCE_COLORS = {0.6: "#087f7a", 0.7: "#a44f10", 0.8: "#2557aa", 0.9: "#84439a"}
HARDWARE_COLORS = ("#a44f10", "#2557aa", "#087f7a", "#84439a")
BASELINE_COLOR = "#515d6b"
INK = "#15283e"
MUTED = "#506477"
MULTIPLIER = FuncFormatter(lambda value, _: f"{value:g}×")
TOKENS = FuncFormatter(lambda value, _: f"{value:,.0f}")


def caption(fig, title, subtitle, *, left):
    fig.text(left, 0.965, title, fontsize=19, color=INK, fontweight="bold", va="top")
    fig.text(left, 0.895, subtitle, fontsize=10, color=MUTED, va="top")


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbc7d2")
    ax.tick_params(color="#bbc7d2", labelcolor=INK)
    ax.grid(axis="y", color="#e2e9f0", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_depth(runs, out):
    rows = [row for row in runs if "depth" in row["studies"] and row["guesses"]]
    depths = sorted({row["guesses"] for row in rows})
    fig, ax = plt.subplots(figsize=(9.1, 5.2))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.19)
    batch = rows[0]["batch"]
    caption(fig, "Speedup vs. speculation depth", f"MiMo-7B on one A100 · Batch {batch} · Decode only", left=0.1)
    style_axis(ax)
    ax.axhline(1, color=BASELINE_COLOR, linewidth=1.15, linestyle="--", label="Ordinary decode")
    for p, color in ACCEPTANCE_COLORS.items():
        series = sorted((row for row in rows if row["accept_prob"] == p), key=lambda row: row["guesses"])
        ax.plot([row["guesses"] for row in series], [row["speedup"] for row in series],
                color=color, marker="o", linewidth=2, label=f"p = {p:g}")
        best = max(series, key=lambda row: row["speedup"])
        ax.scatter(best["guesses"], best["speedup"], s=100, facecolors="none", edgecolors=color, zorder=4)
    ax.set(xlabel="Speculation depth D (draft tokens)", ylabel="Speedup over ordinary decode",
           xticks=depths, xlim=(min(depths) - 0.35, max(depths) + 0.4))
    ax.yaxis.set_major_formatter(MULTIPLIER)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.1, 0.85), loc="upper left", ncols=5,
               frameon=False, borderaxespad=0, fontsize=9)
    fig.text(0.1, 0.035, "Outlined markers indicate the fastest depth tested at each acceptance rate.",
             color=MUTED, fontsize=9)
    save(fig, out / "case1_depth.png")


def plot_batch(runs, nominal, out):
    rows = [row for row in runs if "batch" in row["studies"]]
    batches = sorted({row["batch"] for row in rows})
    infeasible = sorted({row["batch"] for row in rows if not row["fits_gpu"]})
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.2), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.73, bottom=0.17, wspace=0.34)
    caption(fig, "Speedup and throughput vs. batch size", "MiMo-7B on one A100 · D = 3 · Decode only", left=0.09)
    series_styles = [(None, BASELINE_COLOR, "Ordinary decode")]
    series_styles += [(p, ACCEPTANCE_COLORS[p], f"MTP  p = {p:g}") for p in (0.6, 0.8, 0.9)]
    metrics = (
        ("speedup", "Relative latency", "Speedup over ordinary decode", MULTIPLIER),
        ("decode_tokens_per_second", "Aggregate throughput", "Output tokens per second", TOKENS),
    )
    for ax, (field, title, ylabel, formatter) in zip(axes, metrics, strict=True):
        style_axis(ax)
        ax.set_xscale("log", base=2)
        for batch in infeasible:
            ax.axvspan(batch / 1.14, batch * 1.14, color="#fde6e1", zorder=0)
            ax.text(batch, 0.94, "OOM", transform=ax.get_xaxis_transform(), color="#963f38",
                    fontsize=8, ha="center", va="top", fontweight="bold")
        for p, color, label in series_styles:
            series = sorted((row for row in rows if row["accept_prob"] == p), key=lambda row: row["batch"])
            ax.plot([row["batch"] for row in series], [row[field] for row in series],
                    color=color, marker="o", linewidth=2, linestyle="--" if p is None else "-", label=label)
        ax.set_xticks(batches, [str(batch) for batch in batches])
        ax.set(xlabel="Batch size", ylabel=ylabel, xlim=(0.84, batches[-1] * 1.18))
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=9)
        ax.yaxis.set_major_formatter(formatter)
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.09, 0.855), loc="upper left", ncols=4,
               frameon=False, borderaxespad=0, fontsize=9)
    oom = ", ".join(map(str, infeasible))
    fig.text(0.09, 0.035, f"OOM marks tested batch sizes exceeding the {nominal['memory_capacity_gib']:g} GiB capacity ({oom}).",
             color=MUTED, fontsize=9)
    save(fig, out / "case2_batch.png")


def plot_hardware(runs, out):
    rows = [row for row in runs if "hardware" in row["studies"]]
    pairs = {(row["batch"], row["hbm_scale"], row["compute_scale"], bool(row["guesses"])): row for row in rows}
    batches = sorted({row["batch"] for row in rows})
    hbm_values = sorted({row["hbm_scale"] for row in rows})
    compute_values = sorted({row["compute_scale"] for row in rows})
    speedups = [row["speedup"] for row in rows if row["guesses"]]
    vmin = min(1.0, min(speedups))
    vmax = max(speedups)
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 4.6))
    fig.subplots_adjust(left=0.105, right=0.9, bottom=0.17, top=0.8, wspace=0.24)
    caption(fig, "Hardware sensitivity of MTP speedup",
            "MiMo-7B · D = 3 · p = 0.8 · Each cell compares MTP with ordinary decode on the same device", left=0.105)
    for ax, batch in zip(axes, batches, strict=True):
        grid = [[pairs[batch, hbm, compute, True]["speedup"] for hbm in hbm_values] for compute in compute_values]
        heatmap = ax.imshow(grid, origin="lower", cmap="cividis", vmin=vmin, vmax=vmax)
        for iy, ix in product(range(len(compute_values)), range(len(hbm_values))):
            value = grid[iy][ix]
            color = "white" if heatmap.norm(value) < 0.52 else "#111c28"
            ax.text(ix, iy, f"{value:.2f}×", ha="center", va="center", color=color, fontsize=10)
        bx = hbm_values.index(1.0)
        by = compute_values.index(1.0)
        ax.add_patch(Rectangle((bx - 0.48, by - 0.48), 0.96, 0.96, ec="white", fc="none", lw=1.5))
        ax.set_xticks(range(len(hbm_values)), [f"{x:g}×" for x in hbm_values])
        ax.set_yticks(range(len(compute_values)), [f"{x:g}×" for x in compute_values])
        ax.set_title(f"Batch {batch}", color=INK, fontsize=12, fontweight="bold")
        ax.set_xlabel("HBM bandwidth")
        ax.tick_params(length=0, labelcolor=INK)
    axes[0].set_ylabel("Peak FLOPS")
    color_axis = fig.add_axes([0.918, 0.205, 0.012, 0.55])
    fig.colorbar(heatmap, cax=color_axis, format=MULTIPLIER)
    fig.text(0.105, 0.035, "White outline marks the unscaled A100. All three panels share a color scale.",
             color=MUTED, fontsize=9)
    save(fig, out / "case3_hardware.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.4), sharex=True)
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.23, top=0.72, wspace=0.33)
    caption(fig, "Decode throughput vs. compute-to-HBM ratio",
            "MiMo-7B · D = 3 · p = 0.8 · Each line holds HBM bandwidth fixed and varies peak FLOPS", left=0.082)
    ratios = sorted({compute / hbm for compute, hbm in product(compute_values, hbm_values)})
    for ax, batch in zip(axes, batches, strict=True):
        style_axis(ax)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        for hbm, color in zip(hbm_values, HARDWARE_COLORS, strict=True):
            for speculative in (False, True):
                throughput = [pairs[batch, hbm, compute, speculative]["decode_tokens_per_second"]
                              for compute in compute_values]
                ax.plot([compute / hbm for compute in compute_values], throughput, color=color, marker="o",
                        markersize=4.5, linestyle="-" if speculative else "--",
                        markerfacecolor=color if speculative else "white", linewidth=1.5)
        ax.set_xticks(ratios, [f"{ratio:g}" for ratio in ratios])
        ax.tick_params(axis="x", labelsize=9)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 8)))
        ax.yaxis.set_major_formatter(TOKENS)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="y", which="minor", length=0)
        ax.set_title(f"Batch {batch}", color=INK, fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Output tokens per second")
    fig.supxlabel("Peak FLOPS / HBM bandwidth, relative to the unscaled A100", y=0.12, fontsize=11, color=INK)
    bandwidth_handles = [Line2D([], [], color=color, lw=2, label=f"HBM {hbm:g}×")
                         for hbm, color in zip(hbm_values, HARDWARE_COLORS, strict=True)]
    mode_handles = [Line2D([], [], color=BASELINE_COLOR, marker="o", markerfacecolor="white",
                           linestyle="--", label="Ordinary"),
                    Line2D([], [], color=BASELINE_COLOR, marker="o", linestyle="-", label="MTP")]
    fig.legend(bandwidth_handles + mode_handles, [handle.get_label() for handle in bandwidth_handles + mode_handles],
               bbox_to_anchor=(0.082, 0.85), loc="upper left", ncols=6,
               frameon=False, borderaxespad=0, fontsize=9)
    fig.text(0.082, 0.04, "A given ratio can occur at different absolute bandwidths and compute rates.",
             color=MUTED, fontsize=9)
    save(fig, out / "case3_ratio.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    results = json.loads((args.output_dir / "results.json").read_text(encoding="utf-8"))
    runs = results["runs"]
    plot_depth(runs, args.output_dir)
    plot_batch(runs, results["nominal_hardware"], args.output_dir)
    plot_hardware(runs, args.output_dir)
    print(f"Figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
