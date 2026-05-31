"""
ControlNet fine-tuning for image colorization on Places365.

Key design choices (vs. the original "from-scratch" version):
  * Initialise from a pretrained edge ControlNet (default: SoftEdge / HED).
    Edge maps give the diffusion UNet a strong structural prior so the model
    learns *colour fill*, not full re-generation. Other supported preprocessors:
    canny, lineart, scribble, gray (legacy).
  * Train at the project's standardized resolution (256x256 by default, shared
    with every other model); use AMP, gradient checkpointing and gradient
    accumulation so a single 24 GB GPU is enough.
  * Per-epoch SSIM/PSNR on actually-denoised samples (not just noise MSE).
  * Resume from last_state.pt so a host-side reboot doesn't cost a full run.
  * Optional luminance-preservation post-processing: replace the predicted
    image's L (CIE Lab) with the input grayscale L, so structure is locked.
"""

import argparse
import csv
import os
import time
from contextlib import nullcontext
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Resize
from torchvision.utils import make_grid, save_image

import colorization_common as cc

try:
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DDPMScheduler,
        StableDiffusionControlNetPipeline,
        UNet2DConditionModel,
        UniPCMultistepScheduler,
    )
    from transformers import CLIPTextModel, CLIPTokenizer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing dependencies. Install: pip install diffusers transformers accelerate"
    ) from exc


COND_TO_CONTROLNET = {
    "softedge": "lllyasviel/control_v11p_sd15_softedge",
    "canny": "lllyasviel/control_v11p_sd15_canny",
    "lineart": "lllyasviel/control_v11p_sd15_lineart",
    "scribble": "lllyasviel/control_v11p_sd15_scribble",
    "gray": None,  # no pretrained head; init from UNet copy
}


def set_seed(seed: int) -> None:
    cc.set_seed(seed)


# --------------------------------------------------------------------------- #
# Conditioning preprocessors                                                  #
# --------------------------------------------------------------------------- #


class _GrayCond:
    """Replicates the grayscale luminance into 3 channels."""

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"))
        gray = arr.mean(axis=2).astype(np.uint8)
        return Image.fromarray(np.stack([gray] * 3, axis=2))


class _CannyCond:
    def __init__(self, low: int = 100, high: int = 200) -> None:
        self.low = low
        self.high = high

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, self.low, self.high)
        return Image.fromarray(np.stack([edges] * 3, axis=2))


class _AuxCond:
    """Wraps any controlnet_aux detector that takes/returns a PIL image."""

    def __init__(self, detector_cls_name: str) -> None:
        try:
            from controlnet_aux import HEDdetector, LineartDetector, PidiNetDetector
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "controlnet_aux not installed. Install with: pip install controlnet_aux"
            ) from exc

        registry = {
            "HEDdetector": HEDdetector,
            "LineartDetector": LineartDetector,
            "PidiNetDetector": PidiNetDetector,
        }
        cls = registry[detector_cls_name]
        self.detector = cls.from_pretrained("lllyasviel/Annotators")
        self._is_pidi = detector_cls_name == "PidiNetDetector"

    def __call__(self, img: Image.Image) -> Image.Image:
        out = (
            self.detector(img, safe=True, scribble=True)
            if self._is_pidi
            else self.detector(img)
        )
        if isinstance(out, np.ndarray):
            out = Image.fromarray(out)
        return out.convert("RGB")


def build_cond_processor(cond_type: str) -> Callable[[Image.Image], Image.Image]:
    if cond_type == "gray":
        return _GrayCond()
    if cond_type == "canny":
        return _CannyCond()
    if cond_type == "softedge":
        return _AuxCond("HEDdetector")
    if cond_type == "lineart":
        return _AuxCond("LineartDetector")
    if cond_type == "scribble":
        return _AuxCond("PidiNetDetector")
    raise ValueError(f"Unknown cond-type: {cond_type}")


# --------------------------------------------------------------------------- #
# Dataset                                                                     #
# --------------------------------------------------------------------------- #


class PlacesColorCondDataset(Dataset):
    """
    Returns:
      - cond_rgb:   [3, H, W] in [0, 1]  (controlnet conditioning)
      - target_rgb: [3, H, W] in [-1, 1] (VAE input)
      - gray_rgb:   [3, H, W] in [0, 1]  (kept for preview/luminance lock)
    """

    def __init__(
        self,
        base_dataset: Dataset,
        image_size: int,
        cond_processor: Callable[[Image.Image], Image.Image],
    ):
        self.base_dataset = base_dataset
        self.resize = Compose([Resize((image_size, image_size))])
        self.cond_processor = cond_processor

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image, _ = self.base_dataset[idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = self.resize(image).convert("RGB")

        cond_img = self.cond_processor(image)
        if cond_img.size != image.size:
            cond_img = cond_img.resize(image.size, Image.BILINEAR)

        rgb = np.asarray(image).astype(np.float32) / 255.0
        cond = np.asarray(cond_img.convert("RGB")).astype(np.float32) / 255.0
        gray = rgb.mean(axis=2, keepdims=True).repeat(3, axis=2)

        target_t = torch.from_numpy(rgb).permute(2, 0, 1) * 2.0 - 1.0
        cond_t = torch.from_numpy(cond).permute(2, 0, 1)  # [0, 1]
        gray_t = torch.from_numpy(gray).permute(2, 0, 1)  # [0, 1]
        return cond_t, target_t, gray_t


def _make_loader(
    args: argparse.Namespace,
    cond_processor: Callable[[Image.Image], Image.Image],
    manifest_path: str,
    shuffle: bool,
) -> DataLoader:
    base = cc.ManifestImageDataset(args.data_root, manifest_path)
    dataset = PlacesColorCondDataset(base, args.image_size, cond_processor)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
    )


def build_dataloaders(
    args: argparse.Namespace,
    cond_processor: Callable[[Image.Image], Image.Image],
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Train / val / test loaders from the shared subset manifests.

    The same manifests drive every model, so the train/val/test images are
    identical across cWGAN-GP, SD img2img and the ControlNets.
    """
    train_loader = _make_loader(
        args, cond_processor, os.path.join(args.manifest_dir, "train.txt"), True
    )
    val_loader = _make_loader(
        args, cond_processor, os.path.join(args.manifest_dir, "val.txt"), False
    )
    test_path = os.path.join(args.manifest_dir, "test.txt")
    test_loader = (
        _make_loader(args, cond_processor, test_path, False)
        if os.path.isfile(test_path)
        else None
    )
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def build_text_embeddings(
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    tokens = tokenizer(
        ["a realistic color photo"] * batch_size,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return text_encoder(tokens.input_ids.to(device))[0]


# Luminance lock and the RGB PSNR/SSIM protocol are shared across all models.
luminance_lock = cc.luminance_lock
compute_psnr_ssim = cc.compute_psnr_ssim


@torch.no_grad()
def sample_and_score(
    pipe: StableDiffusionControlNetPipeline,
    cond_batch: torch.Tensor,
    target_batch: torch.Tensor,
    gray_batch: torch.Tensor,
    args: argparse.Namespace,
    out_path: Optional[str] = None,
    n_score: Optional[int] = None,
) -> Tuple[float, float]:
    n = n_score if n_score is not None else args.preview_images
    cond_batch = cond_batch[:n]
    target_batch = target_batch[:n]
    gray_batch = gray_batch[:n]

    cond_imgs = [
        Image.fromarray((c.clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        for c in cond_batch
    ]
    generated = pipe(
        prompt=["a realistic color photo"] * len(cond_imgs),
        image=cond_imgs,
        num_inference_steps=args.preview_steps,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.controlnet_conditioning_scale,
    ).images

    psnrs, ssims = [], []
    rows = []
    for i, gen_img in enumerate(generated):
        pred = np.asarray(gen_img).astype(np.float32) / 255.0
        gray_np = gray_batch[i].permute(1, 2, 0).cpu().numpy()
        if args.preserve_luminance:
            pred = luminance_lock(pred, gray_np)
        target = ((target_batch[i].clamp(-1, 1).cpu().permute(1, 2, 0).numpy() + 1.0) / 2.0)
        p, s = compute_psnr_ssim(pred, target)
        psnrs.append(p)
        ssims.append(s)

        if out_path is not None:
            cond_t = cond_batch[i].clamp(0, 1).cpu()
            pred_t = torch.from_numpy(pred).permute(2, 0, 1).float()
            target_t = torch.from_numpy(target).permute(2, 0, 1).float()
            rows.extend([cond_t, pred_t, target_t])

    if out_path is not None and rows:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        save_image(make_grid(rows, nrow=3), out_path)

    return float(np.mean(psnrs)), float(np.mean(ssims))


def append_metrics(path: str, row: Dict[str, float]) -> None:
    fieldnames = ["epoch", "train_mse", "val_mse", "sample_psnr", "sample_ssim"]
    exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def build_optimizer(
    args: argparse.Namespace, params
) -> torch.optim.Optimizer:
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Install bitsandbytes for 8-bit Adam: pip install bitsandbytes"
            ) from exc
        return bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)


# --------------------------------------------------------------------------- #
# Model factory (training-independent; reused by eval + the profiler)         #
# --------------------------------------------------------------------------- #


class ColorizationControlNet:
    """Assembled, runnable ControlNet colorization model.

    Bundles the frozen SD-1.5 components (scheduler/tokenizer/text-encoder/vae/
    unet) with the ControlNet head, and knows how to build a sampling pipeline
    and run inference. This satisfies the "each model must be constructable +
    runnable independent of the training loop" requirement, so the same object
    is used by training, held-out evaluation, and (later) the inference profiler.
    """

    def __init__(self, *, scheduler, tokenizer, text_encoder, vae, unet,
                 controlnet, base_model_id, hf_kwargs, device):
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.vae = vae
        self.unet = unet
        self.controlnet = controlnet
        self.base_model_id = base_model_id
        self.hf_kwargs = hf_kwargs
        self.device = device
        self._pipe: Optional[StableDiffusionControlNetPipeline] = None

    def build_pipeline(self) -> StableDiffusionControlNetPipeline:
        if self._pipe is None:
            self._pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.base_model_id,
                vae=self.vae,
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                unet=self.unet,
                controlnet=self.controlnet,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
                **self.hf_kwargs,
            ).to(self.device)
            self._pipe.scheduler = UniPCMultistepScheduler.from_config(
                self._pipe.scheduler.config
            )
            self._pipe.set_progress_bar_config(disable=True)
        return self._pipe

    @torch.no_grad()
    def sample(self, cond_imgs, prompt="a realistic color photo",
               num_inference_steps=20, guidance_scale=1.5,
               controlnet_conditioning_scale=1.0):
        pipe = self.build_pipeline()
        return pipe(
            prompt=[prompt] * len(cond_imgs),
            image=cond_imgs,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
        ).images

    def free_pipeline(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()


def build_model(args: argparse.Namespace, device: torch.device) -> ColorizationControlNet:
    """Assemble the colorization ControlNet from the (local) SD-1.5 backbone.

    Base SD-1.5 defaults to the local cache shipped in this repo (the runwayml
    org was removed from HF, so it can only load locally). The ControlNet head
    and HED annotators still come from HF on first use.
    """
    base_model_id = args.base_model_id or cc.resolve_local_sd_path()
    hf_kwargs = {
        "cache_dir": args.hf_cache_dir or None,
        "token": args.hf_token or None,
        "local_files_only": args.local_files_only,
    }
    print(f"Loading base model: {base_model_id}")
    scheduler = DDPMScheduler.from_pretrained(base_model_id, subfolder="scheduler", **hf_kwargs)
    tokenizer = CLIPTokenizer.from_pretrained(base_model_id, subfolder="tokenizer", **hf_kwargs)
    text_encoder = CLIPTextModel.from_pretrained(
        base_model_id, subfolder="text_encoder", **hf_kwargs
    ).to(device)
    vae = AutoencoderKL.from_pretrained(base_model_id, subfolder="vae", **hf_kwargs).to(device)
    unet = UNet2DConditionModel.from_pretrained(base_model_id, subfolder="unet", **hf_kwargs).to(device)

    controlnet_id = args.controlnet_id or COND_TO_CONTROLNET[args.cond_type]
    if controlnet_id is None:
        print("Initialising ControlNet from UNet copy (gray cond, training from scratch).")
        controlnet = ControlNetModel.from_unet(unet).to(device)
    else:
        print(f"Loading pretrained ControlNet: {controlnet_id}")
        controlnet = ControlNetModel.from_pretrained(controlnet_id, **hf_kwargs).to(device)

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    return ColorizationControlNet(
        scheduler=scheduler, tokenizer=tokenizer, text_encoder=text_encoder,
        vae=vae, unet=unet, controlnet=controlnet,
        base_model_id=base_model_id, hf_kwargs=hf_kwargs, device=device,
    )


# --------------------------------------------------------------------------- #
# Train                                                                       #
# --------------------------------------------------------------------------- #


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_csv = os.path.join(args.output_dir, "epoch_metrics.csv")

    print(f"Device: {device}")
    print(
        f"Config: cond_type={args.cond_type}, image_size={args.image_size}, "
        f"batch_size={args.batch_size}, grad_accum={args.grad_accum}, "
        f"epochs={args.epochs}, amp={use_amp}, ckpt={args.gradient_checkpointing}"
    )

    model = build_model(args, device)
    hf_kwargs = model.hf_kwargs
    noise_scheduler = model.scheduler
    tokenizer = model.tokenizer
    text_encoder = model.text_encoder
    vae = model.vae
    unet = model.unet
    controlnet = model.controlnet

    n_params_controlnet = cc.count_parameters(controlnet)
    print(f"Trainable ControlNet params: {n_params_controlnet/1e6:.1f}M")

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
        try:
            controlnet.enable_gradient_checkpointing()
        except AttributeError:
            pass
    controlnet.train()

    print(f"Building cond processor: {args.cond_type}")
    cond_processor = build_cond_processor(args.cond_type)
    train_loader, val_loader, test_loader = build_dataloaders(args, cond_processor)
    print(
        f"Batches: train={len(train_loader)} val={len(val_loader)} "
        f"test={len(test_loader) if test_loader else 0}"
    )

    optimizer = build_optimizer(args, controlnet.parameters())
    amp_dtype = torch.bfloat16 if (use_amp and args.bf16) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    vae_scale = getattr(vae.config, "scaling_factor", 0.18215)

    start_epoch = 1
    best_val = float("inf")
    state_path = os.path.join(args.output_dir, "training_state.pt")

    if args.resume and os.path.isfile(state_path):
        print(f"Resuming from {state_path}")
        ckpt = torch.load(state_path, map_location=device)
        controlnet.load_state_dict(ckpt["controlnet"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if use_scaler and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", best_val))
        print(f"Resumed at epoch {start_epoch}, best_val={best_val:.5f}")
    elif os.path.isfile(metrics_csv):
        os.remove(metrics_csv)

    preview_pipe: Optional[StableDiffusionControlNetPipeline] = None

    autocast_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if use_amp
        else nullcontext
    )

    cc.reset_peak_memory(device)
    train_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        controlnet.train()
        train_loss = 0.0
        n_train = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            cond_rgb, target_rgb, _gray_rgb = batch
            cond_rgb = cond_rgb.to(device, non_blocking=True)
            target_rgb = target_rgb.to(device, non_blocking=True)
            bsz = target_rgb.size(0)
            encoder_hidden_states = build_text_embeddings(
                tokenizer, text_encoder, bsz, device
            )

            with torch.no_grad():
                latents = vae.encode(target_rgb).latent_dist.sample() * vae_scale
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (bsz,),
                device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            with autocast_ctx():
                down_samples, mid_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=cond_rgb,
                    return_dict=False,
                )
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                ).sample
                loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                loss = loss / args.grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            train_loss += loss.item() * args.grad_accum
            n_train += 1

            if (step + 1) % args.grad_accum == 0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(controlnet.parameters(), 1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if args.max_train_steps and n_train >= args.max_train_steps:
                break

        avg_train = train_loss / max(1, n_train)

        controlnet.eval()
        val_loss = 0.0
        n_val = 0
        preview_batch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        with torch.no_grad():
            for cond_rgb, target_rgb, gray_rgb in val_loader:
                cond_rgb = cond_rgb.to(device, non_blocking=True)
                target_rgb = target_rgb.to(device, non_blocking=True)
                bsz = target_rgb.size(0)
                encoder_hidden_states = build_text_embeddings(
                    tokenizer, text_encoder, bsz, device
                )

                latents = vae.encode(target_rgb).latent_dist.sample() * vae_scale
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                with autocast_ctx():
                    down_samples, mid_sample = controlnet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=encoder_hidden_states,
                        controlnet_cond=cond_rgb,
                        return_dict=False,
                    )
                    noise_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=encoder_hidden_states,
                        down_block_additional_residuals=down_samples,
                        mid_block_additional_residual=mid_sample,
                    ).sample
                    loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")

                val_loss += loss.item()
                n_val += 1
                if preview_batch is None:
                    preview_batch = (cond_rgb.cpu(), target_rgb.cpu(), gray_rgb.cpu())

        avg_val = val_loss / max(1, n_val)

        sample_psnr = sample_ssim = float("nan")
        if preview_batch is not None:
            if preview_pipe is None:
                preview_pipe = model.build_pipeline()

            do_save = (epoch % args.preview_every == 0) or (epoch == args.epochs)
            preview_path = (
                os.path.join(args.output_dir, f"preview_epoch_{epoch:03d}.png")
                if do_save
                else None
            )
            sample_psnr, sample_ssim = sample_and_score(
                preview_pipe,
                preview_batch[0],
                preview_batch[1],
                preview_batch[2],
                args,
                preview_path,
            )

        append_metrics(
            metrics_csv,
            {
                "epoch": epoch,
                "train_mse": avg_train,
                "val_mse": avg_val,
                "sample_psnr": sample_psnr,
                "sample_ssim": sample_ssim,
            },
        )
        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train_mse={avg_train:.5f} val_mse={avg_val:.5f} "
            f"psnr={sample_psnr:.2f} ssim={sample_ssim:.3f}"
        )

        is_best = avg_val < best_val
        if is_best:
            best_val = avg_val

        torch.save(
            {
                "controlnet": controlnet.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "epoch": epoch,
                "best_val": best_val,
                "args": vars(args),
            },
            state_path,
        )
        torch.save(
            controlnet.state_dict(),
            os.path.join(args.output_dir, "last_controlnet.pt"),
        )
        if is_best:
            torch.save(
                controlnet.state_dict(),
                os.path.join(args.output_dir, "best_controlnet.pt"),
            )

    train_wall_s = time.perf_counter() - train_start
    train_peak_vram_mb = cc.peak_memory_mb(device)

    # ----- Final held-out test evaluation (the cross-model comparison set) ---
    test_psnr = test_ssim = float("nan")
    if test_loader is not None:
        controlnet.eval()
        pipe = model.build_pipeline()
        cc.reset_peak_memory(device)
        psnrs, ssims, n = [], [], 0
        cap = args.test_max_images if args.test_max_images > 0 else None
        infer_t0 = time.perf_counter()
        with torch.no_grad():
            for cond_rgb, target_rgb, gray_rgb in test_loader:
                if cap is not None and n >= cap:
                    break
                save_path = (
                    os.path.join(args.output_dir, "test_samples.png") if n == 0 else None
                )
                p, s = sample_and_score(
                    pipe, cond_rgb, target_rgb, gray_rgb, args,
                    save_path, n_score=cond_rgb.size(0),
                )
                psnrs.append(p)
                ssims.append(s)
                n += cond_rgb.size(0)
        test_psnr = float(np.mean(psnrs)) if psnrs else float("nan")
        test_ssim = float(np.mean(ssims)) if ssims else float("nan")
        infer_wall_s = time.perf_counter() - infer_t0
        print(
            f"TEST | PSNR={test_psnr:.2f} SSIM={test_ssim:.3f} "
            f"(n={n}, {args.preview_steps} steps, {infer_wall_s:.1f}s total)"
        )

    summary = cc.resource_summary(
        device, f"controlnet-{args.cond_type}", n_params_controlnet, args.image_size,
        extra={
            "trained": True,
            "cond_type": args.cond_type,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "inference_steps": args.preview_steps,
            "guidance_scale": args.guidance_scale,
            "controlnet_conditioning_scale": args.controlnet_conditioning_scale,
            "preserve_luminance": args.preserve_luminance,
            "train_wall_s": round(train_wall_s, 2),
            "train_peak_vram_mb": round(train_peak_vram_mb, 1),
            "best_val_mse": best_val,
            "test_psnr": test_psnr,
            "test_ssim": test_ssim,
        },
    )
    cc.write_json(os.path.join(args.output_dir, "resource_summary.json"), summary)

    model.free_pipeline()
    print(
        f"Done. Best val_mse={best_val:.5f}. "
        f"Summary -> {os.path.join(args.output_dir, 'resource_summary.json')}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ControlNet recolour fine-tuning on Places365."
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--manifest-dir", type=str, default="./subset",
                        help="Directory with train.txt / val.txt / test.txt from make_subset.py.")
    parser.add_argument("--output-dir", type=str, default="./runs/controlnet_recolor")
    parser.add_argument(
        "--base-model-id", type=str, default="",
        help="Base SD model; default = local SD-1.5 cache shipped in this repo.",
    )
    parser.add_argument(
        "--cond-type",
        type=str,
        default="softedge",
        choices=list(COND_TO_CONTROLNET.keys()),
        help="Conditioning preprocessor (default: softedge / HED).",
    )
    parser.add_argument(
        "--controlnet-id",
        type=str,
        default="",
        help="Override the pretrained ControlNet checkpoint id.",
    )
    parser.add_argument("--image-size", type=int, default=cc.DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-train-steps", type=int, default=0,
                        help="Optional cap on optimizer steps per epoch (0 = unlimited).")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-every", type=int, default=1)
    parser.add_argument("--preview-images", type=int, default=4)
    parser.add_argument("--preview-steps", type=int, default=20)
    parser.add_argument(
        "--test-max-images", type=int, default=0,
        help="Cap images scored in the final held-out test eval (0 = all). "
             "Diffusion eval is expensive (~steps x images), so cap if needed.",
    )
    parser.add_argument(
        "--controlnet-conditioning-scale", type=float, default=1.0,
        help="Strength of ControlNet at inference (1.0 = trust the cond fully).",
    )
    parser.add_argument(
        "--guidance-scale", type=float, default=1.5,
        help="CFG scale at preview inference. Lower keeps the cond stream dominant.",
    )
    parser.add_argument(
        "--preserve-luminance", action="store_true", default=True,
        help="Replace L-channel of pred with L of input grayscale (locks structure).",
    )
    parser.add_argument(
        "--no-preserve-luminance", dest="preserve_luminance", action="store_false",
    )
    parser.add_argument(
        "--amp", action="store_true", default=True,
        help="Mixed precision (default on, requires CUDA).",
    )
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument(
        "--bf16", action="store_true", default=True,
        help="Use bfloat16 (default; safer than fp16 for SD-VAE on Ampere+).",
    )
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument(
        "--gradient-checkpointing", action="store_true", default=True,
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )
    parser.add_argument(
        "--use-8bit-adam", action="store_true",
        help="Use bitsandbytes AdamW8bit (saves ~6 GB; requires bitsandbytes).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from training_state.pt in --output-dir if present.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN", ""),
        help="HF token (or HF_TOKEN env var).",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default=os.environ.get("HF_HOME", ""),
        help="Optional HF cache directory.",
    )
    parser.add_argument(
        "--local-files-only", action="store_true",
        help="Only load from local HF cache.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
