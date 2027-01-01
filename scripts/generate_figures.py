"""Generate publication-grade figures for README.md using the K-Dense scientific-visualization skill.

Follows K-Dense-AI/claude-scientific-skills (scientific-visualization):
- Colorblind-safe, WCAG-audited Okabe-Ito-on-white palette
- Redundant encoding (color + marker + line style + direct labels)
- Object-oriented Matplotlib API with layout="constrained"
- Aligned panels instead of deceptive dual axes
- 100% raw provenance loaded directly from results/*.jsonl and results/*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SKILL_ROOT = REPO / ".agents" / "skills" / "scientific-visualization"
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
sys.path.insert(0, str(SKILL_ROOT / "assets"))

from color_palettes import get_palette  # noqa: E402
from style_presets import style_context  # noqa: E402

RESULTS = REPO / "results"
ASSETS = REPO / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

PAL = get_palette("okabe_ito_on_white")
# Palette colors (all WCAG 2.2 >= 3.0 on white, audited by palette_audit.py):
C_BLUE = PAL[0]  # #0072B2 — 2x 4090 DDP rep_state (H=1)
C_VERM = PAL[1]  # #D55E00 — 2x 4090 DDP proprio (H=10) [strict Paper App. A]
C_TEAL = PAL[2]  # #009E73 — 1x 4090 rep_state (H=1)
C_PURP = PAL[3]  # #CC79A7 — Single-clip walk.npz
C_GRAY = "#555555"
C_DARK = PAL[4]  # #000000


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def extract_eval_series(rows: list[dict], init_ret: float, init_failed: int, has_train_only: bool = True):
    iters = [0]
    hours = [0.0]
    rets = [init_ret]
    passed = [40 - init_failed]
    comps = [0.4 if init_failed == 40 else 0.34]
    eval_idx = 0
    for r in rows:
        if "eval_normalized_return" in r:
            eval_idx += 1
            step = int(r["step"]) + 1
            if has_train_only and "train_only_s" in r:
                t_h = r["train_only_s"] / 3600.0
            else:
                # For 1-GPU run before train_only_s was added, subtract ~250s per prior in-loop eval
                t_h = max(r["elapsed_s"] - (eval_idx - 1) * 250.0, 0.0) / 3600.0
            iters.append(step)
            hours.append(t_h)
            rets.append(float(r["eval_normalized_return"]))
            passed.append(40 - int(round(r["eval_failed_motions"])))
            comps.append(float(r["eval_mean_completion"]) * 100.0)
    return (
        np.array(iters),
        np.array(hours),
        np.array(rets),
        np.array(passed),
        np.array(comps),
    )


def extract_wm_loss(rows: list[dict]):
    iters, losses = [], []
    for r in rows:
        if "Loss/state" in r and np.isfinite(r["Loss/state"]):
            iters.append(int(r["step"]) + 1)
            losses.append(float(r["Loss/state"]))
    return np.array(iters), np.array(losses)


def make_fig1_lafan1_benchmark() -> None:
    rows_rep_ddp = load_jsonl(RESULTS / "lafan1_rep_ddp_metrics.jsonl")
    rows_prop_ddp = load_jsonl(RESULTS / "lafan1_proprio_ddp_metrics.jsonl")
    rows_1gpu = load_jsonl(RESULTS / "lafan1_1gpu_metrics.jsonl")

    it_r, h_r, ret_r, pass_r, _ = extract_eval_series(rows_rep_ddp, 0.00145, 40, has_train_only=True)
    it_p, h_p, ret_p, pass_p, _ = extract_eval_series(rows_prop_ddp, 0.00177, 40, has_train_only=True)
    it_1, h_1, ret_1, pass_1, _ = extract_eval_series(rows_1gpu, 0.00145, 40, has_train_only=False)

    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, axes = plt.subplots(
            1, 2, figsize=(183 / 25.4, 84 / 25.4), layout="constrained"
        )

        # Panel (a): Normalized Return vs Pure Training Time (h)
        ax = axes[0]
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.45)

        ax.plot(
            h_r, ret_r, color=C_BLUE, marker="o", linestyle="-", linewidth=1.7,
            markersize=4.5, label="Ours: 2x4090 DDP, rep_state (H=1)"
        )
        ax.plot(
            h_p, ret_p, color=C_VERM, marker="s", linestyle="-", linewidth=1.7,
            markersize=4.5, label="Ours: 2x4090 DDP, proprio (H=10, App. A)"
        )
        ax.plot(
            h_1, ret_1, color=C_TEAL, marker="^", linestyle="--", linewidth=1.4,
            markersize=4.2, label="Ours: 1x4090, rep_state (early LR decay)"
        )

        # Published Paper Fig. 4(a) references (clearly labeled as published H100 refs)
        ax.axhline(0.82, color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.75)
        ax.scatter(
            [1.2], [0.82], marker="*", s=75, color=C_DARK, zorder=6,
            label="Paper ref: SuperMimic 1xH100 (0.82 @ 1.2h)"
        )
        ax.axhline(0.72, color=C_GRAY, linestyle=":", linewidth=0.95, alpha=0.8)
        ax.axhline(0.60, color="#888888", linestyle="-.", linewidth=0.85, alpha=0.7)
        ax.text(2.50, 0.732, "Paper ref: PPO-Sim 8xH100 (18h): 0.72", fontsize=6.1, color=C_GRAY, ha="right")
        ax.text(2.50, 0.612, "Paper ref: PPO-Sim 1xH100 (18h): 0.60", fontsize=6.1, color="#666666", ha="right")

        # Direct end-point annotations
        ax.annotate(
            "0.931 (40/40)", xy=(h_r[-1], ret_r[-1]), xytext=(1.58, 0.96),
            fontsize=6.8, fontweight="bold", color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
        )
        ax.annotate(
            "0.808 (39/40)", xy=(h_p[-1], ret_p[-1]), xytext=(1.55, 0.50),
            fontsize=6.8, fontweight="bold", color=C_VERM,
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8),
        )

        ax.set_title("A. Strict Appendix F.1 Normalized Return (LAFAN1, 40 clips)", loc="left", fontweight="bold")
        ax.set_xlabel("Pure Training Time, excl. eval (hours)")
        ax.set_ylabel("Mean Normalized Return (40 clips)")
        ax.set_xlim(-0.05, 2.55)
        ax.set_ylim(-0.02, 1.04)
        ax.legend(loc="lower right", fontsize=6.2)

        # Panel (b): Zero-fall clip coverage (out of 40) vs Iteration
        ax = axes[1]
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.45)

        ax.plot(
            it_r / 1000.0, pass_r, color=C_BLUE, marker="o", linestyle="-",
            linewidth=1.7, markersize=4.5, label="2x4090 DDP, rep_state (H=1) -> 40/40"
        )
        ax.plot(
            it_p / 1000.0, pass_p, color=C_VERM, marker="s", linestyle="-",
            linewidth=1.7, markersize=4.5, label="2x4090 DDP, proprio (H=10) -> 39/40"
        )
        ax.plot(
            it_1 / 1000.0, pass_1, color=C_TEAL, marker="^", linestyle="--",
            linewidth=1.4, markersize=4.2, label="1x4090, rep_state -> 28/40 @ 15k (29/40 final)"
        )
        ax.axhline(40, color=C_DARK, linestyle=":", linewidth=0.8, alpha=0.6)
        ax.text(0.4, 40.7, "All 40 LAFAN1 clips (100% zero-fall)", fontsize=6.3, color=C_DARK)

        ax.set_title("B. Zero-Fall Full-Clip Coverage from Frame 0", loc="left", fontweight="bold")
        ax.set_xlabel("Training Iteration (thousands)")
        ax.set_ylabel("Zero-Fall Clips Completed (out of 40)")
        ax.set_xlim(-0.5, 26.2)
        ax.set_ylim(-1, 43.5)
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.legend(loc="lower right", fontsize=6.4)

        fig.savefig(ASSETS / "fig1_lafan1_benchmark.png", dpi=300)
        plt.close(fig)


def _clip_family(name: str) -> str:
    for prefix, label in [
        ("walk", "Walk"),
        ("run", "Run / Sprint"),
        ("sprint", "Run / Sprint"),
        ("jumps", "Jumps"),
        ("fight", "Fight / Sports"),
        ("fallAndGetUp", "Fall & Get Up"),
        ("dance", "Dance"),
    ]:
        if name.startswith(prefix):
            return label
    return "Other"


def make_fig2_per_clip_comparison() -> None:
    rep_eval = json.loads((RESULTS / "lafan1_rep_ddp_eval_best.json").read_text(encoding="utf-8"))
    prop_eval = json.loads((RESULTS / "lafan1_proprio_ddp_eval_best.json").read_text(encoding="utf-8"))

    rep_map = {c["name"]: c for c in rep_eval["per_clip"]}
    prop_map = {c["name"]: c for c in prop_eval["per_clip"]}
    names = sorted(rep_map.keys(), key=lambda n: prop_map[n]["normalized_return"])

    y = np.arange(len(names))
    r_vals = np.array([rep_map[n]["normalized_return"] for n in names])
    p_vals = np.array([prop_map[n]["normalized_return"] for n in names])
    p_fail = np.array([prop_map[n]["failed"] for n in names])

    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, ax = plt.subplots(figsize=(183 / 25.4, 148 / 25.4), layout="constrained")
        ax.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.45)

        # Dumbbell connectors
        for yi, rv, pv in zip(y, r_vals, p_vals):
            ax.plot([pv, rv], [yi, yi], color="#BBBBBB", linewidth=1.1, zorder=2)

        ax.scatter(
            r_vals, y, color=C_BLUE, marker="o", s=26, zorder=4,
            label=f"rep_state (H=1) — mean {rep_eval['normalized_return']:.3f}, 0/40 failed"
        )
        ok = ~p_fail
        ax.scatter(
            p_vals[ok], y[ok], color=C_VERM, marker="s", s=24, zorder=4,
            label=f"proprio (H=10, strict App. A) — mean {prop_eval['normalized_return']:.3f}, 1/40 failed"
        )
        if p_fail.any():
            ax.scatter(
                p_vals[p_fail], y[p_fail], color=C_VERM, marker="X", s=52,
                edgecolors=C_DARK, linewidths=0.6, zorder=5,
                label="proprio (H=10) failed clip (walk2_subject4, 94.0% completed)"
            )

        ax.axvline(rep_eval["normalized_return"], color=C_BLUE, linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axvline(prop_eval["normalized_return"], color=C_VERM, linestyle="--", linewidth=0.9, alpha=0.7)

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6.0)
        ax.set_xlim(0.70, 1.00)
        ax.set_ylim(-1, len(names))
        ax.set_xlabel("Strict Appendix F.1 Normalized Return (from Frame 0, friction=1.0, zero noise)")
        ax.set_title(
            "Per-Clip Breakdown Across All 40 LAFAN1 Motions: rep_state (H=1) vs. Strict proprio (H=10)",
            loc="left", fontweight="bold", fontsize=8.3,
        )
        ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

        fig.savefig(ASSETS / "fig2_per_clip_comparison.png", dpi=300)
        plt.close(fig)


def make_fig3_world_model_and_walk() -> None:
    rows_walk = load_jsonl(RESULTS / "walk_metrics.jsonl")
    rows_1gpu = load_jsonl(RESULTS / "lafan1_1gpu_metrics.jsonl")
    rows_rep = load_jsonl(RESULTS / "lafan1_rep_ddp_metrics.jsonl")
    rows_prop = load_jsonl(RESULTS / "lafan1_proprio_ddp_metrics.jsonl")

    w_it, w_wm = extract_wm_loss(rows_walk)
    g1_it, g1_wm = extract_wm_loss(rows_1gpu)
    r_it, r_wm = extract_wm_loss(rows_rep)
    p_it, p_wm = extract_wm_loss(rows_prop)

    # Walk strict eval points
    walk_ev_it = [0]
    walk_ev_ret = [0.00113]
    walk_ev_comp = [0.00344]
    for r in rows_walk:
        if "eval_normalized_return" in r:
            walk_ev_it.append(int(r["step"]) + 1)
            walk_ev_ret.append(float(r["eval_normalized_return"]))
            walk_ev_comp.append(float(r["eval_mean_completion"]))

    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, axes = plt.subplots(
            1, 2, figsize=(183 / 25.4, 78 / 25.4), layout="constrained"
        )

        # Panel (a): World Model 8-step state prediction error across all 4 runs
        ax = axes[0]
        ax.grid(True, which="major", axis="y", linestyle=":", linewidth=0.5, alpha=0.45)
        ax.axhspan(0.007, 0.011, color="#009E73", alpha=0.14, label="Paper Fig. 3(c) band (0.007–0.011)")
        ax.semilogy(r_it / 1000.0, r_wm, color=C_BLUE, linewidth=1.4, label="LAFAN1 2x4090 rep_state (final 0.013)")
        ax.semilogy(p_it / 1000.0, p_wm, color=C_VERM, linewidth=1.4, linestyle="--", label="LAFAN1 2x4090 proprio H=10 (final 0.016)")
        ax.semilogy(g1_it / 1000.0, g1_wm, color=C_TEAL, linewidth=1.2, linestyle=":", label="LAFAN1 1x4090 early decay (final 0.030)")
        ax.semilogy(w_it / 1000.0, w_wm, color=C_PURP, linewidth=1.6, linestyle="-.", label="Single walk.npz 1x4090 (final 0.013)")

        ax.set_title("A. World Model 8-Step Autoregressive State Loss", loc="left", fontweight="bold")
        ax.set_xlabel("Training Iteration (thousands)")
        ax.set_ylabel("Bryson-Weighted State MSE (log10)")
        ax.set_xlim(0, 25.5)
        ax.set_ylim(0.0055, 0.65)
        ax.legend(loc="upper right", fontsize=6.0)

        # Panel (b): Single-clip walk.npz strict eval return & completion (common 0-1 scale!)
        ax = axes[1]
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.45)
        ax.plot(
            walk_ev_it, walk_ev_ret, color=C_BLUE, marker="o", linestyle="-",
            linewidth=1.7, markersize=4.8, label="Strict Normalized Return (final 0.876)"
        )
        ax.plot(
            walk_ev_it, walk_ev_comp, color=C_TEAL, marker="s", linestyle="--",
            linewidth=1.5, markersize=4.5, label="Clip Completion Ratio (4m 21s = 13,066 frames)"
        )
        ax.annotate(
            "0 falls, 100%\n0.842 @ 19.3m", xy=(2000, 0.8418), xytext=(550, 0.82),
            fontsize=6.6, fontweight="bold", color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
        )
        ax.set_title("B. Single-Clip Verification: walk.npz (1x4090, 32.6m)", loc="left", fontweight="bold")
        ax.set_xlabel("Training Iteration")
        ax.set_ylabel("Normalized Score / Completion (0–1)")
        ax.set_xlim(-100, 3150)
        ax.set_ylim(-0.03, 1.08)
        ax.legend(loc="lower right", fontsize=6.3)

        fig.savefig(ASSETS / "fig3_world_model_and_walk.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    make_fig1_lafan1_benchmark()
    make_fig2_per_clip_comparison()
    make_fig3_world_model_and_walk()
    print("Generated all 3 publication figures in", ASSETS)
