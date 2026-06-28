"""Generate cross-model comparison + training-curve plots from ./runs.

Reads each run's ``resource_summary.json`` and ``epoch_metrics.csv`` (no pandas;
stdlib csv + numpy only) and writes PNG figures into ``./figures``. Safe to run
on CPU; no model weights are loaded.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "./runs"
FIG = "./figures"

# (label, run-dir, test_psnr_key, test_ssim_key) — the canonical rows.
MODELS = [
    ("WGAN-GP", "wgan_gp"),
    ("SD img2img (s=0.3)", "sd_img2img_s0.3"),
    ("ControlNet-Canny", "controlnet_canny"),
    ("ControlNet-HED", "controlnet_hed"),
]


def load_summary(run_dir: str) -> Optional[dict]:
    path = os.path.join(RUNS, run_dir, "resource_summary.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_csv(run_dir: str) -> List[Dict[str, str]]:
    path = os.path.join(RUNS, run_dir, "epoch_metrics.csv")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _test_psnr(s: dict) -> Optional[float]:
    if s is None:
        return None
    if "test_psnr" in s:
        return s["test_psnr"]
    if isinstance(s.get("test_metrics"), dict):
        return s["test_metrics"].get("psnr")
    return None


def _test_ssim(s: dict) -> Optional[float]:
    if s is None:
        return None
    if "test_ssim" in s:
        return s["test_ssim"]
    if isinstance(s.get("test_metrics"), dict):
        return s["test_metrics"].get("ssim")
    return None


def _params_m(s: dict) -> Optional[float]:
    return None if s is None else s.get("param_count_millions")


def _train_hours(s: dict) -> float:
    if s is None:
        return 0.0
    return float(s.get("train_wall_s", 0.0)) / 3600.0


def fig_quality_bars(summaries: Dict[str, dict]) -> None:
    labels = [m[0] for m in MODELS]
    psnr = [_test_psnr(summaries[m[1]]) for m in MODELS]
    ssim = [_test_ssim(summaries[m[1]]) for m in MODELS]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, vals, title, ylab in (
        (axes[0], psnr, "Held-out Test PSNR (higher is better)", "PSNR (dB)"),
        (axes[1], ssim, "Held-out Test SSIM (higher is better)", "SSIM"),
    ):
        bars = ax.bar(labels, vals, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=20)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, max(v for v in psnr if v) * 1.15)
    axes[1].set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "quality_comparison.png"), dpi=150)
    plt.close(fig)


def fig_resource_bars(summaries: Dict[str, dict]) -> None:
    labels = [m[0] for m in MODELS]
    params = [_params_m(summaries[m[1]]) for m in MODELS]
    hours = [_train_hours(summaries[m[1]]) for m in MODELS]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bars0 = axes[0].bar(labels, params, color=colors)
    axes[0].set_title("Parameter count (millions, log scale)")
    axes[0].set_ylabel("Params (M)")
    axes[0].set_yscale("log")
    for b, v in zip(bars0, params):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}M",
                     ha="center", va="bottom", fontsize=9)

    bars1 = axes[1].bar(labels, hours, color=colors)
    axes[1].set_title("Training wall-clock time (hours)")
    axes[1].set_ylabel("Hours")
    for b, v in zip(bars1, hours):
        axes[1].text(b.get_x() + b.get_width() / 2, v,
                     ("0 (no training)" if v == 0 else f"{v:.1f}h"),
                     ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "resource_comparison.png"), dpi=150)
    plt.close(fig)


def fig_wgan_curves() -> None:
    rows = load_csv("wgan_gp")
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]
    val_psnr = [float(r["val_psnr"]) for r in rows]
    val_ssim = [float(r["val_ssim"]) for r in rows]
    train_l1 = [float(r["train_l1"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(ep, val_psnr, color="#4C72B0", label="val PSNR")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation PSNR (dB)", color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")
    ax2 = ax1.twinx()
    ax2.plot(ep, val_ssim, color="#C44E52", label="val SSIM")
    ax2.set_ylabel("Validation SSIM", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")
    ax1.set_title("WGAN-GP training: validation quality vs epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "wgan_curves.png"), dpi=150)
    plt.close(fig)


def fig_controlnet_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for run_dir, label, color in (
        ("controlnet_canny", "Canny", "#55A868"),
        ("controlnet_hed", "HED", "#C44E52"),
    ):
        rows = load_csv(run_dir)
        if not rows:
            continue
        ep = [int(r["epoch"]) for r in rows]
        train_mse = [float(r["train_mse"]) for r in rows]
        val_mse = [float(r["val_mse"]) for r in rows]
        axes[0].plot(ep, train_mse, marker="o", color=color, label=f"{label} train")
        axes[0].plot(ep, val_mse, marker="x", linestyle="--", color=color,
                     label=f"{label} val")
    axes[0].set_title("ControlNet denoising MSE vs epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (noise prediction)")
    axes[0].legend(fontsize=8)

    for run_dir, label, color in (
        ("controlnet_canny", "Canny", "#55A868"),
        ("controlnet_hed", "HED", "#C44E52"),
    ):
        rows = load_csv(run_dir)
        if not rows:
            continue
        ep = [int(r["epoch"]) for r in rows]
        psnr = [float(r["sample_psnr"]) for r in rows]
        axes[1].plot(ep, psnr, marker="o", color=color, label=f"{label} sample PSNR")
    axes[1].set_title("ControlNet preview-sample PSNR vs epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Preview PSNR (dB)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "controlnet_curves.png"), dpi=150)
    plt.close(fig)


def fig_sd_strength_sweep() -> None:
    pts = []
    for run_dir in ("sd_img2img_s0.3", "sd_img2img", "sd_img2img_s0.7"):
        s = load_summary(run_dir)
        if s is None:
            continue
        pts.append((s.get("strength"), _test_psnr(s), _test_ssim(s),
                    s.get("mean_latency_s")))
    if not pts:
        return
    pts.sort(key=lambda x: x[0])
    strengths = [p[0] for p in pts]
    psnr = [p[1] for p in pts]
    ssim = [p[2] for p in pts]
    lat = [p[3] for p in pts]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(strengths, psnr, marker="o", color="#4C72B0", label="PSNR")
    ax1.set_xlabel("img2img strength")
    ax1.set_ylabel("Test PSNR (dB)", color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")
    for x, y in zip(strengths, psnr):
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6))
    ax2 = ax1.twinx()
    ax2.plot(strengths, ssim, marker="s", color="#C44E52", label="SSIM")
    ax2.set_ylabel("Test SSIM", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")
    ax1.set_title("SD img2img: quality vs denoising strength\n"
                  f"(latency {lat[0]*1000:.0f}-{lat[-1]*1000:.0f} ms/img)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sd_strength_sweep.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    summaries = {m[1]: load_summary(m[1]) for m in MODELS}
    missing = [k for k, v in summaries.items() if v is None]
    if missing:
        print(f"WARNING: missing summaries for {missing}")
    fig_quality_bars(summaries)
    fig_resource_bars(summaries)
    fig_wgan_curves()
    fig_controlnet_curves()
    fig_sd_strength_sweep()
    print(f"Wrote figures to {FIG}/:")
    for p in sorted(os.listdir(FIG)):
        print(f"  {p}")


if __name__ == "__main__":
    main()
