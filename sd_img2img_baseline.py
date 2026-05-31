"""Stable Diffusion img2img colorization baseline (NO training).

This is the "vanilla / pretrained diffusion" low-resource reference point: take
the pretrained SD-1.5 backbone shipped in this repo and run plain img2img on the
grayscale image, then (optionally) luminance-lock the result so structure is
preserved. No fine-tuning, no ControlNet - just the off-the-shelf model.

It is evaluated on the SAME held-out test manifest as every other model, with the
SAME RGB PSNR/SSIM protocol (``colorization_common``), so it slots straight into
the cross-model comparison. Resource stats (param count, peak VRAM, per-image
latency) are logged for the limited-resources story.

Example:
    python sd_img2img_baseline.py --strength 0.5 --steps 30 --max-images 200
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Tuple

import numpy as np
import torch
from PIL import Image

import colorization_common as cc

try:
    from diffusers import StableDiffusionImg2ImgPipeline, UniPCMultistepScheduler
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing diffusers. Install: pip install -r requirements-controlnet.txt"
    ) from exc


def to_grayscale_rgb(img: Image.Image) -> Image.Image:
    """Mean-luminance grayscale replicated to 3 channels (matches cond inputs)."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    gray = arr.mean(axis=2)
    return Image.fromarray(np.stack([gray] * 3, axis=2).astype(np.uint8))


def build_pipeline(args: argparse.Namespace, device: torch.device) -> StableDiffusionImg2ImgPipeline:
    base = args.base_model_id or cc.resolve_local_sd_path()
    print(f"Loading SD img2img base: {base}")
    dtype = torch.float16 if (device.type == "cuda" and args.fp16) else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        base,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def run(args: argparse.Namespace) -> dict:
    cc.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    pipe = build_pipeline(args, device)

    # Param count of the components that actually run.
    params = (
        cc.count_parameters(pipe.unet)
        + cc.count_parameters(pipe.vae)
        + cc.count_parameters(pipe.text_encoder)
    )
    print(f"Pipeline params (unet+vae+text_encoder): {params/1e6:.1f}M")

    test_manifest = os.path.join(args.manifest_dir, "test.txt")
    paths = cc.read_manifest(test_manifest)
    if args.max_images > 0:
        paths = paths[: args.max_images]
    print(f"Evaluating {len(paths)} test images at {args.image_size}px "
          f"(strength={args.strength}, steps={args.steps}).")

    metrics_path = os.path.join(args.output_dir, "test_metrics.csv")
    fieldnames = ["path", "psnr", "ssim", "lpips", "latency_s"]
    psnrs, ssims, lats = [], [], []

    cc.reset_peak_memory(device)
    grid_rows = []
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, rel in enumerate(paths):
            img = Image.open(os.path.join(args.data_root, rel)).convert("RGB")
            img = img.resize((args.image_size, args.image_size), Image.BICUBIC)
            gray = to_grayscale_rgb(img)
            gt_rgb = np.asarray(img).astype(np.float32) / 255.0
            gray_rgb = np.asarray(gray).astype(np.float32) / 255.0

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = pipe(
                prompt=args.prompt,
                image=gray,
                strength=args.strength,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
            ).images[0]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency = time.perf_counter() - t0

            pred = np.asarray(out).astype(np.float32) / 255.0
            if args.preserve_luminance:
                pred = cc.luminance_lock(pred, gray_rgb)

            psnr, ssim = cc.compute_psnr_ssim(pred, gt_rgb)
            lpips_val = cc.compute_lpips(pred, gt_rgb) if args.lpips else float("nan")
            psnrs.append(psnr)
            ssims.append(ssim)
            lats.append(latency)
            writer.writerow({
                "path": rel, "psnr": psnr, "ssim": ssim,
                "lpips": lpips_val, "latency_s": round(latency, 4),
            })

            if i < args.preview_images:
                grid_rows.append((gray_rgb, pred, gt_rgb))

    if grid_rows:
        _save_grid(grid_rows, os.path.join(args.output_dir, "samples.png"))

    mean_psnr = float(np.mean(psnrs)) if psnrs else float("nan")
    mean_ssim = float(np.mean(ssims)) if ssims else float("nan")
    mean_lat = float(np.mean(lats)) if lats else float("nan")
    print(f"TEST | PSNR={mean_psnr:.2f} SSIM={mean_ssim:.3f} "
          f"mean_latency={mean_lat*1000:.0f}ms/img (n={len(psnrs)})")

    summary = cc.resource_summary(
        device, "sd-img2img", params, args.image_size,
        extra={
            "trained": False,
            "strength": args.strength,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "preserve_luminance": args.preserve_luminance,
            "test_psnr": mean_psnr,
            "test_ssim": mean_ssim,
            "mean_latency_s": mean_lat,
            "inference_peak_vram_mb": round(cc.peak_memory_mb(device), 1),
            "n_test_images": len(psnrs),
        },
    )
    cc.write_json(os.path.join(args.output_dir, "resource_summary.json"), summary)
    print(f"Done. Summary -> {os.path.join(args.output_dir, 'resource_summary.json')}")
    return summary


def _save_grid(rows, out_path: str) -> None:
    from torchvision.utils import make_grid, save_image

    flat = []
    for gray, pred, gt in rows:
        for arr in (gray, pred, gt):
            flat.append(torch.from_numpy(np.clip(arr, 0, 1)).permute(2, 0, 1).float())
    save_image(make_grid(flat, nrow=3), out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SD-1.5 img2img colorization baseline (no training).")
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--manifest-dir", type=str, default="./subset")
    p.add_argument("--output-dir", type=str, default="./runs/sd_img2img")
    p.add_argument("--base-model-id", type=str, default="",
                   help="Override base model; default = local SD-1.5 cache.")
    p.add_argument("--image-size", type=int, default=cc.DEFAULT_IMAGE_SIZE)
    p.add_argument("--prompt", type=str, default="a realistic color photo")
    p.add_argument("--strength", type=float, default=0.5,
                   help="img2img denoising strength (lower = closer to grayscale input).")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance-scale", type=float, default=4.0)
    p.add_argument("--preserve-luminance", action="store_true", default=True)
    p.add_argument("--no-preserve-luminance", dest="preserve_luminance", action="store_false")
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--lpips", action="store_true", help="Also compute LPIPS (needs lpips pkg).")
    p.add_argument("--max-images", type=int, default=0,
                   help="Cap number of test images (0 = all).")
    p.add_argument("--preview-images", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
