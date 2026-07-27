"""Inference benchmark for the limited-resource colorization study.

Answers the professor's request: "add an inference benchmark comparing latency,
throughput, and VRAM usage across models" before the final write-up.

It measures the *inference-time* resource cost of each model under the shared
256x256 protocol, independently of training:

  * cWGAN-GP        - one generator forward pass ``G(L, noise) -> ab``.
  * SD img2img      - one full img2img denoise loop on the grayscale input.
  * ControlNet      - one full ControlNet denoise loop on the edge conditioning
                      (canny / softedge-HED).

For each model x batch-size (x diffusion step count) it reports:

  * latency         - median wall-clock per forward/pipeline call (ms),
  * per-image latency (ms/img) and throughput (img/s),
  * peak inference VRAM (``torch.cuda.max_memory_allocated``),
  * parameter count of the components that actually run at inference.

Inference cost depends on architecture, input shape and precision - NOT on the
learned weight values (a forward pass with random-init weights times identically
to one with trained weights). So the benchmark loads trained checkpoints when
they are available, but random-init / from-scratch heads give the same numbers
and are used as a fallback so the tool runs even before/without training.

Everything routes through the local SD-1.5 cache shipped in this repo, so no
network access is required.

Typical usage (run once per model; rows accumulate in benchmark_all.csv), then
regenerate the cross-model figures::

    python benchmark.py --model wgan_gp    --batch-size 1 8 16 32
    python benchmark.py --model sd_img2img --batch-size 1 4 8 --steps 30 --strength 0.3
    python benchmark.py --model controlnet --cond-type softedge --batch-size 1 4 --steps 20
    python benchmark.py --model controlnet --cond-type canny    --batch-size 1 4 --steps 20
    python benchmark.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from statistics import median, pstdev
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

import colorization_common as cc

COMBINED_CSV = "benchmark_all.csv"

CSV_FIELDS = [
    "model",
    "precision",
    "device",
    "image_size",
    "batch_size",
    "steps",
    "param_count_millions",
    "latency_ms",          # median per pipeline/forward call
    "latency_ms_std",
    "latency_ms_per_image",
    "throughput_img_s",
    "peak_vram_mb",
    "warmup",
    "repeats",
]


# --------------------------------------------------------------------------- #
# Timing engine (model-agnostic)                                              #
# --------------------------------------------------------------------------- #
def time_op(
    run_fn: Callable[[], None],
    device: torch.device,
    warmup: int,
    repeats: int,
) -> List[float]:
    """Return per-call latencies (seconds) over ``repeats`` timed iterations.

    ``warmup`` throwaway iterations run first (kernel autotune / lazy init /
    CUDA graph capture) and are not timed. GPU timing uses ``cuda.Event`` with a
    synchronize; CPU timing uses ``perf_counter``.
    """
    for _ in range(max(0, warmup)):
        run_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    latencies: List[float] = []
    for _ in range(repeats):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            start.record()
            run_fn()
            end.record()
            torch.cuda.synchronize(device)
            latencies.append(start.elapsed_time(end) / 1000.0)  # ms -> s
        else:
            t0 = time.perf_counter()
            run_fn()
            latencies.append(time.perf_counter() - t0)
    return latencies


# --------------------------------------------------------------------------- #
# Model adapters                                                              #
# --------------------------------------------------------------------------- #
class Adapter:
    """Uniform interface the timing engine drives.

    ``label``       - name written to the CSV (e.g. ``controlnet-softedge``).
    ``params``      - parameter count of everything that runs at inference.
    ``make_run``    - build a zero-arg closure for a given (batch_size, steps).
    ``supports_steps`` - whether the ``--steps`` sweep is meaningful (diffusion).
    """

    def __init__(
        self,
        label: str,
        params: int,
        make_run: Callable[[int, Optional[int]], Callable[[], None]],
        supports_steps: bool,
    ):
        self.label = label
        self.params = params
        self.make_run = make_run
        self.supports_steps = supports_steps


def _rand_gray_pils(batch_size: int, size: int):
    """A batch of distinct random grayscale RGB PIL images (img2img input)."""
    from PIL import Image

    imgs = []
    for _ in range(batch_size):
        g = np.random.randint(0, 256, size=(size, size), dtype=np.uint8)
        imgs.append(Image.fromarray(np.stack([g] * 3, axis=2)))
    return imgs


def _rand_cond_pils(batch_size: int, size: int):
    """A batch of distinct random edge-map-like RGB PIL images (ControlNet cond).

    Inference latency of the denoise loop is independent of the conditioning
    *content*, so random maps are used - this deliberately excludes the cheap
    one-off edge-detector preprocessing, which is not part of the sampling loop.
    """
    from PIL import Image

    imgs = []
    for _ in range(batch_size):
        a = np.random.randint(0, 256, size=(size, size, 3), dtype=np.uint8)
        imgs.append(Image.fromarray(a))
    return imgs


def build_wgan_adapter(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> Adapter:
    from wgan_gp_places365 import ConditionalGenerator

    gen = ConditionalGenerator(noise_channels=1).to(device)
    if args.weights and os.path.isfile(args.weights):
        ckpt = torch.load(args.weights, map_location=device)
        state = ckpt.get("generator", ckpt) if isinstance(ckpt, dict) else ckpt
        gen.load_state_dict(state)
        print(f"Loaded WGAN-GP generator weights: {args.weights}")
    else:
        print("WGAN-GP: using random-init generator (latency is weight-agnostic).")
    gen = gen.to(dtype).eval()
    params = cc.count_parameters(gen)
    h = w = args.image_size

    def make_run(batch_size: int, steps: Optional[int]) -> Callable[[], None]:
        l = torch.rand(batch_size, 1, h, w, device=device, dtype=dtype)
        noise = torch.randn(batch_size, 1, h, w, device=device, dtype=dtype)

        def run() -> None:
            with torch.inference_mode():
                gen(l, noise)

        return run

    return Adapter("cwgan-gp", params, make_run, supports_steps=False)


def build_sd_img2img_adapter(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> Adapter:
    import sd_img2img_baseline as sd

    pipe_args = argparse.Namespace(base_model_id="", fp16=(dtype == torch.float16))
    pipe = sd.build_pipeline(pipe_args, device)
    params = (
        cc.count_parameters(pipe.unet)
        + cc.count_parameters(pipe.vae)
        + cc.count_parameters(pipe.text_encoder)
    )

    def make_run(batch_size: int, steps: Optional[int]) -> Callable[[], None]:
        imgs = _rand_gray_pils(batch_size, args.image_size)
        n_steps = steps if steps else 30

        def run() -> None:
            with torch.inference_mode():
                pipe(
                    prompt=["a realistic color photo"] * len(imgs),
                    image=imgs,
                    strength=args.strength,
                    num_inference_steps=n_steps,
                    guidance_scale=args.guidance_scale,
                )

        return run

    return Adapter("sd-img2img", params, make_run, supports_steps=True)


def build_controlnet_adapter(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> Adapter:
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DDPMScheduler,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTokenizer

    import controlnet_recolor_places365 as cn

    base = args.base_model_id or cc.resolve_local_sd_path()
    print(f"ControlNet: loading local SD-1.5 backbone from {base}")
    load_kw = {"torch_dtype": dtype} if dtype == torch.float16 else {}

    scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", **load_kw).to(device)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", **load_kw).to(device)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", **load_kw).to(device)

    # ControlNet head initialised from the UNet copy (identical architecture to
    # the pretrained control_v11p_sd15 heads) so no network fetch is needed. If
    # trained weights are supplied they are loaded, but latency is weight-agnostic.
    controlnet = ControlNetModel.from_unet(unet)
    if args.weights and os.path.isfile(args.weights):
        sd_state = torch.load(args.weights, map_location="cpu")
        controlnet.load_state_dict(sd_state)
        print(f"Loaded ControlNet weights: {args.weights}")
    else:
        print("ControlNet: using from-UNet head (latency is weight-agnostic).")
    controlnet = controlnet.to(device=device, dtype=dtype)

    model = cn.ColorizationControlNet(
        scheduler=scheduler,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        unet=unet,
        controlnet=controlnet,
        base_model_id=base,
        hf_kwargs={"local_files_only": True},
        device=device,
    )
    model.build_pipeline()

    params = (
        cc.count_parameters(unet)
        + cc.count_parameters(vae)
        + cc.count_parameters(text_encoder)
        + cc.count_parameters(controlnet)
    )

    def make_run(batch_size: int, steps: Optional[int]) -> Callable[[], None]:
        imgs = _rand_cond_pils(batch_size, args.image_size)
        n_steps = steps if steps else 20

        def run() -> None:
            with torch.inference_mode():
                model.sample(
                    imgs,
                    num_inference_steps=n_steps,
                    guidance_scale=args.guidance_scale,
                    controlnet_conditioning_scale=args.controlnet_conditioning_scale,
                )

        return run

    return Adapter(f"controlnet-{args.cond_type}", params, make_run, supports_steps=True)


ADAPTERS = {
    "wgan_gp": build_wgan_adapter,
    "sd_img2img": build_sd_img2img_adapter,
    "controlnet": build_controlnet_adapter,
}


# --------------------------------------------------------------------------- #
# CSV / JSON output                                                           #
# --------------------------------------------------------------------------- #
def append_combined(output_dir: str, rows: List[Dict]) -> str:
    """Append rows to the shared cross-model CSV, replacing stale rows for the
    same (model, precision, image_size, batch_size, steps) key."""
    path = os.path.join(output_dir, COMBINED_CSV)
    existing: List[Dict] = []
    if os.path.isfile(path):
        with open(path, newline="") as f:
            existing = list(csv.DictReader(f))

    def key(r: Dict) -> Tuple:
        return (
            str(r["model"]),
            str(r["precision"]),
            str(r["image_size"]),
            str(r["batch_size"]),
            str(r["steps"]),
        )

    new_keys = {key(r) for r in rows}
    merged = [r for r in existing if key(r) not in new_keys] + rows
    merged.sort(key=lambda r: (str(r["model"]), int(float(r["batch_size"])), str(r["steps"])))

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)
    return path


# --------------------------------------------------------------------------- #
# Plotting                                                                     #
# --------------------------------------------------------------------------- #
def plot_from_csv(output_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = os.path.join(output_dir, COMBINED_CSV)
    if not os.path.isfile(path):
        print(f"No {path} to plot from.")
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("Combined CSV is empty; nothing to plot.")
        return

    for r in rows:
        r["batch_size"] = int(float(r["batch_size"]))
        r["latency_ms"] = float(r["latency_ms"])
        r["latency_ms_per_image"] = float(r["latency_ms_per_image"])
        r["throughput_img_s"] = float(r["throughput_img_s"])
        r["peak_vram_mb"] = float(r["peak_vram_mb"]) if r["peak_vram_mb"] not in ("", "nan") else float("nan")

    # A "series" is one (model, precision) pair so fp16 and fp32 curves for the
    # same model never get chained into one zig-zag line.
    groups = sorted({(r["model"], r["precision"]) for r in rows})
    multi_prec = {
        m for m in {g[0] for g in groups}
        if len({p for mm, p in groups if mm == m}) > 1
    }

    def glabel(model: str, prec: str) -> str:
        return f"{model} ({prec})" if model in multi_prec else model

    def series(model: str, prec: str, ykey: str) -> Tuple[List[int], List[float]]:
        # Pick the most common step count for this (model, precision) sweep.
        sub = [r for r in rows if r["model"] == model and r["precision"] == prec]
        steps_vals = [r["steps"] for r in sub]
        pref = max(set(steps_vals), key=steps_vals.count) if steps_vals else ""
        sub = [r for r in sub if r["steps"] == pref]
        sub.sort(key=lambda r: r["batch_size"])
        return [r["batch_size"] for r in sub], [r[ykey] for r in sub]

    # 1) latency (per image) vs batch size
    plt.figure(figsize=(7, 5))
    for m, prec in groups:
        xs, ys = series(m, prec, "latency_ms_per_image")
        if xs:
            plt.plot(xs, ys, marker="o", label=glabel(m, prec))
    plt.xlabel("Batch size")
    plt.ylabel("Latency (ms / image)")
    plt.title("Inference latency per image vs batch size")
    plt.yscale("log")
    plt.grid(True, which="both", ls=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    out1 = os.path.join(output_dir, "latency_per_image_vs_batch.png")
    plt.savefig(out1, dpi=150)
    plt.close()

    # 2) throughput vs batch size
    plt.figure(figsize=(7, 5))
    for m, prec in groups:
        xs, ys = series(m, prec, "throughput_img_s")
        if xs:
            plt.plot(xs, ys, marker="o", label=glabel(m, prec))
    plt.xlabel("Batch size")
    plt.ylabel("Throughput (images / s)")
    plt.title("Inference throughput vs batch size")
    plt.yscale("log")
    plt.grid(True, which="both", ls=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    out2 = os.path.join(output_dir, "throughput_vs_batch.png")
    plt.savefig(out2, dpi=150)
    plt.close()

    # 3) per-image latency at batch size 1 (headline "diffusion is Nx slower").
    # Prefer the fp16 row (the deployment precision) when a model has both.
    bs1 = [r for r in rows if r["batch_size"] == 1]
    models = sorted({r["model"] for r in rows})
    if bs1:
        by_model: Dict[str, float] = {}
        vram_by_model: Dict[str, float] = {}
        for m in models:
            sub = [r for r in bs1 if r["model"] == m]
            if not sub:
                continue
            precs = {r["precision"] for r in sub}
            prec = "fp16" if "fp16" in precs else sorted(precs)[0]
            sub = [r for r in sub if r["precision"] == prec]
            steps_vals = [r["steps"] for r in sub]
            pref = max(set(steps_vals), key=steps_vals.count)
            sub = [r for r in sub if r["steps"] == pref]
            by_model[m] = sub[0]["latency_ms_per_image"]
            vram_by_model[m] = sub[0]["peak_vram_mb"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        names = list(by_model.keys())
        ax1.bar(names, [by_model[n] for n in names], color="tab:blue")
        ax1.set_ylabel("Latency (ms / image)")
        ax1.set_title("Per-image latency @ batch=1")
        ax1.set_yscale("log")
        ax1.tick_params(axis="x", rotation=30)
        ax2.bar(names, [vram_by_model[n] for n in names], color="tab:orange")
        ax2.set_ylabel("Peak inference VRAM (MB)")
        ax2.set_title("Peak inference VRAM @ batch=1")
        ax2.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        out3 = os.path.join(output_dir, "latency_vram_bar_bs1.png")
        plt.savefig(out3, dpi=150)
        plt.close()
        print(f"Wrote figures:\n  {out1}\n  {out2}\n  {out3}")
    else:
        print(f"Wrote figures:\n  {out1}\n  {out2}")


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)

    if args.plot_only:
        plot_from_csv(args.output_dir)
        return

    cc.set_seed(args.seed)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA not available - running on CPU. VRAM will be NaN and "
              "diffusion timings will be impractically slow. Use a GPU for the "
              "numbers that go in the paper.")

    dtype = torch.float16 if (args.precision == "fp16" and device.type == "cuda") else torch.float32
    if args.precision == "fp16" and device.type != "cuda":
        print("fp16 requested but no CUDA; falling back to fp32 on CPU.")

    adapter = ADAPTERS[args.model](args, device, dtype)
    print(f"\nModel: {adapter.label} | params={adapter.params/1e6:.1f}M | "
          f"precision={args.precision} | device={device} | res={args.image_size}")

    steps_list: List[Optional[int]] = (
        list(args.steps) if (adapter.supports_steps and args.steps) else [None]
    )

    rows: List[Dict] = []
    for bs in args.batch_size:
        for steps in steps_list:
            cc.reset_peak_memory(device)
            run_fn = adapter.make_run(bs, steps)
            lats = time_op(run_fn, device, args.warmup, args.repeats)
            peak = cc.peak_memory_mb(device)

            med_s = median(lats)
            std_s = pstdev(lats) if len(lats) > 1 else 0.0
            per_img_ms = (med_s / bs) * 1000.0
            throughput = bs / med_s if med_s > 0 else float("nan")

            row = {
                "model": adapter.label,
                "precision": args.precision,
                "device": device.type,
                "image_size": args.image_size,
                "batch_size": bs,
                "steps": steps if steps is not None else "",
                "param_count_millions": round(adapter.params / 1e6, 3),
                "latency_ms": round(med_s * 1000.0, 3),
                "latency_ms_std": round(std_s * 1000.0, 3),
                "latency_ms_per_image": round(per_img_ms, 3),
                "throughput_img_s": round(throughput, 3),
                "peak_vram_mb": round(peak, 1) if peak == peak else float("nan"),
                "warmup": args.warmup,
                "repeats": args.repeats,
            }
            rows.append(row)
            steps_str = f"steps={steps} " if steps is not None else ""
            print(
                f"  bs={bs:<3} {steps_str}| latency={row['latency_ms']:.1f}ms "
                f"({per_img_ms:.1f}ms/img) throughput={throughput:.2f} img/s "
                f"peak_vram={row['peak_vram_mb']}MB"
            )

    # Per-model CSV.
    per_model_csv = os.path.join(args.output_dir, f"{args.model}_{args.cond_type}_benchmark.csv"
                                 if args.model == "controlnet"
                                 else f"{args.model}_benchmark.csv")
    with open(per_model_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    combined = append_combined(args.output_dir, rows)
    print(f"\nWrote {per_model_csv}")
    print(f"Updated {combined}")

    if not args.no_plot:
        plot_from_csv(args.output_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-model inference benchmark for colorization.")
    p.add_argument("--model", choices=list(ADAPTERS.keys()),
                   help="Which model to benchmark (omit with --plot-only).")
    p.add_argument("--batch-size", type=int, nargs="+", default=[1],
                   help="One or more batch sizes to sweep.")
    p.add_argument("--steps", type=int, nargs="*", default=[20],
                   help="Diffusion sampling steps to sweep (ignored for wgan_gp).")
    p.add_argument("--image-size", type=int, default=cc.DEFAULT_IMAGE_SIZE)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="fp16 (default, GPU only) or fp32.")
    p.add_argument("--warmup", type=int, default=3, help="Untimed warmup iterations.")
    p.add_argument("--repeats", type=int, default=10, help="Timed iterations (median reported).")
    # Diffusion knobs (kept identical to the training/eval defaults).
    p.add_argument("--strength", type=float, default=0.3, help="img2img denoising strength.")
    p.add_argument("--guidance-scale", type=float, default=1.5)
    p.add_argument("--controlnet-conditioning-scale", type=float, default=1.0)
    p.add_argument("--cond-type", type=str, default="softedge",
                   choices=["softedge", "canny", "lineart", "scribble", "gray"],
                   help="ControlNet conditioning type (labels the run).")
    p.add_argument("--base-model-id", type=str, default="",
                   help="Override base SD model; default = local SD-1.5 cache.")
    p.add_argument("--weights", type=str, default="",
                   help="Optional trained checkpoint (wgan generator or controlnet). "
                        "Latency is weight-agnostic; loading is optional.")
    p.add_argument("--device", type=str, default="",
                   help="Force device, e.g. cuda / cuda:0 / cpu (default: auto).")
    p.add_argument("--output-dir", type=str, default="./runs/benchmark")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plot", action="store_true", help="Skip figure generation.")
    p.add_argument("--plot-only", action="store_true",
                   help="Only (re)generate figures from the combined CSV, no timing.")
    args = p.parse_args()
    if not args.plot_only and not args.model:
        p.error("--model is required unless --plot-only is given.")
    return args


if __name__ == "__main__":
    run(parse_args())
