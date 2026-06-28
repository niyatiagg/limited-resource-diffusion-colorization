"""Aligned qualitative comparison: every model colorizing the SAME test images.

Layout (one row per test image):
    [ Grayscale input | WGAN-GP | SD img2img (s=0.3) | ControlNet-Canny |
      ControlNet-HED | Ground truth ]

The first column is the grayscale input and the last is the ground truth, with
each trained model's prediction in between. All models read the same shared
``subset/test.txt`` manifest and the same 256px protocol, so the columns are
directly comparable. Output: ``figures/qualitative_comparison.png``.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import colorization_common as cc
import controlnet_recolor_places365 as cnet
from sd_img2img_baseline import build_pipeline as sd_build_pipeline, to_grayscale_rgb
from wgan_gp_places365 import ConditionalGenerator

IMG = cc.DEFAULT_IMAGE_SIZE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIG = "./figures"


def load_test_images(k: int) -> List[Tuple[str, Image.Image]]:
    paths = cc.read_manifest(os.path.join("subset", "test.txt"))[:k]
    out = []
    for rel in paths:
        im = Image.open(os.path.join("data", rel)).convert("RGB").resize(
            (IMG, IMG), Image.BICUBIC
        )
        out.append((rel, im))
    return out


def gray_rgb01(im: Image.Image) -> np.ndarray:
    arr = np.asarray(im).astype(np.float32) / 255.0
    return arr.mean(axis=2, keepdims=True).repeat(3, axis=2)


@torch.no_grad()
def run_wgan(images) -> List[np.ndarray]:
    print("  [WGAN-GP] loading generator ...")
    gen = ConditionalGenerator(noise_channels=1).to(DEVICE)
    ckpt = torch.load("runs/wgan_gp/best_checkpoint.pt", map_location=DEVICE)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()
    outs = []
    for _, im in images:
        arr = np.asarray(im)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
        l01 = lab[:, :, 0:1] / 255.0
        l_t = torch.from_numpy(l01).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        ab = gen(l_t, torch.zeros_like(l_t))[0].cpu().numpy().transpose(1, 2, 0)
        outs.append(cc.lab_to_rgb01(l01[:, :, 0], ab))
    del gen
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return outs


@torch.no_grad()
def run_sd(images) -> List[np.ndarray]:
    print("  [SD img2img] building pipeline ...")
    args = argparse.Namespace(base_model_id="", fp16=True)
    pipe = sd_build_pipeline(args, DEVICE)
    outs = []
    for _, im in images:
        gray = to_grayscale_rgb(im)
        out = pipe(
            prompt="a realistic color photo",
            image=gray,
            strength=0.3,
            num_inference_steps=30,
            guidance_scale=4.0,
        ).images[0]
        pred = np.asarray(out).astype(np.float32) / 255.0
        outs.append(cc.luminance_lock(pred, np.asarray(gray).astype(np.float32) / 255.0))
    del pipe
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return outs


@torch.no_grad()
def run_controlnet(images, cond_type: str, ckpt_path: str) -> List[np.ndarray]:
    print(f"  [ControlNet-{cond_type}] building model + loading {ckpt_path} ...")
    args = argparse.Namespace(
        base_model_id="", hf_cache_dir="", hf_token="",
        local_files_only=False, controlnet_id="", cond_type=cond_type,
    )
    model = cnet.build_model(args, DEVICE)
    model.controlnet.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.controlnet.eval()
    proc = cnet.build_cond_processor(cond_type)
    outs = []
    for _, im in images:
        cond_img = proc(im)
        if cond_img.size != im.size:
            cond_img = cond_img.resize(im.size, Image.BILINEAR)
        result = model.sample(
            [cond_img], num_inference_steps=20, guidance_scale=1.5,
            controlnet_conditioning_scale=1.0,
        )[0]
        pred = np.asarray(result).astype(np.float32) / 255.0
        outs.append(cc.luminance_lock(pred, gray_rgb01(im)))
    model.free_pipeline()
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return outs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-images", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(FIG, exist_ok=True)
    cc.set_seed(args.seed)
    images = load_test_images(args.num_images)
    print(f"Comparing {len(images)} test images at {IMG}px on {DEVICE} ...")

    gray = [gray_rgb01(im) for _, im in images]
    gt = [np.asarray(im).astype(np.float32) / 255.0 for _, im in images]

    cols = [
        ("Grayscale input", gray),
        ("WGAN-GP", run_wgan(images)),
        ("SD img2img (s=0.3)", run_sd(images)),
        ("ControlNet-Canny", run_controlnet(images, "canny",
                                            "runs/controlnet_canny/best_controlnet.pt")),
        ("ControlNet-HED", run_controlnet(images, "softedge",
                                          "runs/controlnet_hed/best_controlnet.pt")),
        ("Ground truth", gt),
    ]

    n_rows, n_cols = len(images), len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.1 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    for c, (title, imgs) in enumerate(cols):
        for r in range(n_rows):
            ax = axes[r, c]
            ax.imshow(np.clip(imgs[r], 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11)
    fig.suptitle(
        "Colorization comparison on shared held-out test images "
        "(256px, identical protocol)",
        fontsize=13, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = os.path.join(FIG, "qualitative_comparison.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
