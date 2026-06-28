"""Conditional WGAN-GP for LAB colorization on Places365 (publication baseline).

This replaces the old Pix2Pix-style cGAN's BCE adversarial objective with a
Wasserstein critic + gradient penalty (Gulrajani et al., 2017):

  * Generator: unchanged conv encoder/decoder, maps L + noise -> ab (Tanh).
  * Critic (was PatchDiscriminator): no sigmoid, BatchNorm -> InstanceNorm
    (BatchNorm is incompatible with the per-sample gradient penalty), outputs a
    raw score map whose mean is the Wasserstein estimate.
  * Loss: critic maximises  E[C(real)] - E[C(fake)] - lambda_gp * GP;
          generator minimises -E[C(fake)] + lambda_l1 * L1(ab).
  * n_critic critic updates per generator step; Adam betas (0.0, 0.9).

Consistency (professor's #4) is enforced via the shared subset manifests and the
shared RGB metric protocol in ``colorization_common``. Resource accounting
(professor's #5) - param count, wall-clock training time, peak VRAM - is logged.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.transforms import Compose, Resize
from torchvision.utils import make_grid, save_image

import colorization_common as cc


# --------------------------------------------------------------------------- #
# Dataset                                                                     #
# --------------------------------------------------------------------------- #
class PlacesColorizationDataset(Dataset):
    """Returns (l_input [1,H,W] in [0,1], ab_target [2,H,W] in ~[-1,1])."""

    def __init__(self, base_dataset: Dataset, image_size: int):
        self.base_dataset = base_dataset
        self.resize = Compose([Resize((image_size, image_size))])

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, _ = self.base_dataset[idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = self.resize(image).convert("RGB")
        image_np = np.array(image)

        lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_channel = lab[:, :, 0:1] / 255.0
        ab_channels = (lab[:, :, 1:3] - 128.0) / 128.0

        l_tensor = torch.from_numpy(l_channel).permute(2, 0, 1)
        ab_tensor = torch.from_numpy(ab_channels).permute(2, 0, 1)
        return l_tensor, ab_tensor


# --------------------------------------------------------------------------- #
# Models                                                                      #
# --------------------------------------------------------------------------- #
class ConditionalGenerator(nn.Module):
    """Maps L + noise -> ab; noise gives stochasticity (1 extra channel)."""

    def __init__(self, noise_channels: int = 1):
        super().__init__()
        in_ch = 1 + noise_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, l: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([l, noise], dim=1))


class PatchCritic(nn.Module):
    """PatchGAN critic for WGAN-GP: input L+ab (3 ch), InstanceNorm, no sigmoid.

    Outputs a score map; ``.mean()`` over it is the per-image Wasserstein score.
    InstanceNorm (not BatchNorm) is used so the gradient penalty stays valid.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(128, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(256, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(512, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(512, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
            ]
        )

    def forward(self, lab_input: torch.Tensor) -> torch.Tensor:
        x = lab_input
        for layer in self.layers:
            x = layer(x)
        return x


def concat_l_ab(l: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    return torch.cat([l, ab], dim=1)


def gradient_penalty(
    critic: nn.Module,
    real_in: torch.Tensor,
    fake_in: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """WGAN-GP gradient penalty on interpolated L+ab inputs."""
    bsz = real_in.size(0)
    eps = torch.rand(bsz, 1, 1, 1, device=device)
    interp = (eps * real_in + (1.0 - eps) * fake_in).requires_grad_(True)
    score = critic(interp)
    grads = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads = grads.reshape(bsz, -1)
    gp = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
    return gp


# --------------------------------------------------------------------------- #
# Reconstruction / metrics helpers                                            #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def reconstruct_rgb01(l_tensor: torch.Tensor, ab_tensor: torch.Tensor) -> np.ndarray:
    """L (input) + ab -> RGB[0,1], per the project's metric protocol."""
    l_np = l_tensor.detach().cpu().numpy()
    ab_np = ab_tensor.detach().cpu().numpy()
    return cc.lab_to_rgb01(l_np[0], np.transpose(ab_np, (1, 2, 0)))


@torch.no_grad()
def evaluate_split(
    generator: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion_l1: nn.Module,
) -> Dict[str, float]:
    """Mean L1(ab) + RGB PSNR/SSIM over a loader (noise=0 for determinism)."""
    generator.eval()
    l1_sum, psnr_sum, ssim_sum, n_imgs, n_batches = 0.0, 0.0, 0.0, 0, 0
    for l_input, ab_target in loader:
        l_input = l_input.to(device)
        ab_target = ab_target.to(device)
        noise = torch.zeros_like(l_input)
        pred_ab = generator(l_input, noise)
        l1_sum += criterion_l1(pred_ab, ab_target).item()
        n_batches += 1
        for i in range(l_input.size(0)):
            pred_rgb = cc.lab_to_rgb01(
                l_input[i, 0].cpu().numpy(),
                pred_ab[i].cpu().numpy().transpose(1, 2, 0),
            )
            gt_rgb = cc.lab_to_rgb01(
                l_input[i, 0].cpu().numpy(),
                ab_target[i].cpu().numpy().transpose(1, 2, 0),
            )
            psnr, ssim = cc.compute_psnr_ssim(pred_rgb, gt_rgb)
            psnr_sum += psnr
            ssim_sum += ssim
            n_imgs += 1
    return {
        "l1": l1_sum / max(1, n_batches),
        "psnr": psnr_sum / max(1, n_imgs),
        "ssim": ssim_sum / max(1, n_imgs),
        "n_images": n_imgs,
    }


@torch.no_grad()
def save_preview(
    generator: nn.Module,
    batch_l: torch.Tensor,
    batch_ab: torch.Tensor,
    device: torch.device,
    out_path: str,
    max_images: int = 4,
) -> None:
    generator.eval()
    batch_l = batch_l[:max_images].to(device)
    batch_ab = batch_ab[:max_images].to(device)
    noise = torch.zeros_like(batch_l)
    pred_ab = generator(batch_l, noise)

    rows = []
    for i in range(batch_l.size(0)):
        gray = batch_l[i].repeat(3, 1, 1).cpu()
        pred_rgb = torch.from_numpy(reconstruct_rgb01(batch_l[i], pred_ab[i])).permute(2, 0, 1)
        gt_rgb = torch.from_numpy(reconstruct_rgb01(batch_l[i], batch_ab[i])).permute(2, 0, 1)
        rows.extend([gray, pred_rgb, gt_rgb])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    save_image(make_grid(rows, nrow=3), out_path)


# --------------------------------------------------------------------------- #
# Data loaders (shared manifests)                                             #
# --------------------------------------------------------------------------- #
def build_loaders(args: argparse.Namespace):
    def make(split_file: str, shuffle: bool) -> DataLoader:
        base = cc.ManifestImageDataset(args.data_root, split_file)
        ds = PlacesColorizationDataset(base, args.image_size)
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=shuffle,  # critic GP prefers full batches
        )

    train_loader = make(os.path.join(args.manifest_dir, "train.txt"), True)
    val_loader = make(os.path.join(args.manifest_dir, "val.txt"), False)
    test_file = os.path.join(args.manifest_dir, "test.txt")
    test_loader = make(test_file, False) if os.path.isfile(test_file) else None
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- #
# Train                                                                       #
# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> Dict[str, Any]:
    cc.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(
        f"WGAN-GP | lr={args.lr} n_critic={args.n_critic} lambda_gp={args.lambda_gp} "
        f"lambda_l1={args.lambda_l1} bs={args.batch_size} epochs={args.epochs} "
        f"res={args.image_size} -> {args.output_dir}"
    )

    train_loader, val_loader, test_loader = build_loaders(args)
    print(
        f"Batches: train={len(train_loader)} val={len(val_loader)} "
        f"test={len(test_loader) if test_loader else 0}"
    )

    generator = ConditionalGenerator(noise_channels=1).to(device)
    critic = PatchCritic().to(device)
    criterion_l1 = nn.L1Loss()

    opt_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    opt_c = optim.Adam(critic.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    n_params_g = cc.count_parameters(generator)
    n_params_c = cc.count_parameters(critic)
    print(f"Params: generator={n_params_g/1e6:.3f}M critic={n_params_c/1e6:.3f}M")

    metrics_path = os.path.join(args.output_dir, "epoch_metrics.csv")
    if os.path.isfile(metrics_path):
        os.remove(metrics_path)
    fieldnames = [
        "epoch", "train_c", "train_g", "train_l1", "gp",
        "val_l1", "val_psnr", "val_ssim", "epoch_wall_s",
    ]

    h = w = args.image_size
    best_val_psnr = -float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    stopped_early = False
    completed_epochs = 0
    train_start = None

    print(
        f"Early stopping: min_epochs={args.min_epochs} max_epochs={args.epochs} "
        f"patience={args.patience} min_delta={args.min_delta} (monitor=val_psnr)"
    )

    with cc.resource_tracker(device, "train") as train_stats:
        train_start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            epoch_t0 = time.perf_counter()
            generator.train()
            critic.train()
            run_c = run_g = run_l1 = run_gp = 0.0
            n_g_steps = 0

            train_iter = iter(train_loader)
            for l_input, ab_target in train_iter:
                l_input = l_input.to(device, non_blocking=True)
                ab_target = ab_target.to(device, non_blocking=True)
                bsz = l_input.size(0)

                # ----- Critic updates (n_critic per generator step) -----
                for _ in range(args.n_critic):
                    noise = torch.randn(bsz, 1, h, w, device=device)
                    with torch.no_grad():
                        fake_ab = generator(l_input, noise)
                    real_in = concat_l_ab(l_input, ab_target)
                    fake_in = concat_l_ab(l_input, fake_ab)

                    c_real = critic(real_in).mean()
                    c_fake = critic(fake_in).mean()
                    gp = gradient_penalty(critic, real_in, fake_in.detach(), device)
                    loss_c = c_fake - c_real + args.lambda_gp * gp

                    opt_c.zero_grad(set_to_none=True)
                    loss_c.backward()
                    opt_c.step()

                run_c += loss_c.item()
                run_gp += gp.item()

                # ----- Generator update -----
                noise_g = torch.randn(bsz, 1, h, w, device=device)
                fake_ab_g = generator(l_input, noise_g)
                fake_in_g = concat_l_ab(l_input, fake_ab_g)
                loss_g_adv = -critic(fake_in_g).mean()
                loss_g_l1 = criterion_l1(fake_ab_g, ab_target)
                loss_g = loss_g_adv + args.lambda_l1 * loss_g_l1

                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                opt_g.step()

                run_g += loss_g.item()
                run_l1 += loss_g_l1.item()
                n_g_steps += 1

            denom = max(1, n_g_steps)
            train_c = run_c / denom
            train_g = run_g / denom
            train_l1 = run_l1 / denom
            gp_avg = run_gp / denom

            val = evaluate_split(generator, val_loader, device, criterion_l1)
            epoch_wall = time.perf_counter() - epoch_t0

            with open(metrics_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if epoch == 1:
                    writer.writeheader()
                writer.writerow({
                    "epoch": epoch, "train_c": train_c, "train_g": train_g,
                    "train_l1": train_l1, "gp": gp_avg, "val_l1": val["l1"],
                    "val_psnr": val["psnr"], "val_ssim": val["ssim"],
                    "epoch_wall_s": round(epoch_wall, 2),
                })
            print(
                f"Epoch [{epoch}/{args.epochs}] C={train_c:.3f} G={train_g:.3f} "
                f"L1={train_l1:.4f} GP={gp_avg:.3f} | "
                f"val_L1={val['l1']:.4f} val_PSNR={val['psnr']:.2f} "
                f"val_SSIM={val['ssim']:.3f} ({epoch_wall:.1f}s)"
            )

            # Previews from the val split.
            for l_b, ab_b in val_loader:
                save_preview(
                    generator, l_b, ab_b, device,
                    os.path.join(args.output_dir, f"preview_epoch_{epoch:03d}.png"),
                )
                break

            torch.save(
                {"generator": generator.state_dict(), "critic": critic.state_dict(),
                 "epoch": epoch},
                os.path.join(args.output_dir, "last_checkpoint.pt"),
            )

            completed_epochs = epoch
            if val["psnr"] > best_val_psnr + args.min_delta:
                best_val_psnr = val["psnr"]
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {"generator": generator.state_dict(), "critic": critic.state_dict(),
                     "epoch": epoch, "val_psnr": val["psnr"]},
                    os.path.join(args.output_dir, "best_checkpoint.pt"),
                )
            else:
                epochs_no_improve += 1
                print(
                    f"  no val_psnr improvement for {epochs_no_improve} epoch(s) "
                    f"(best={best_val_psnr:.2f} @ epoch {best_epoch})"
                )

            # Guarantee >= min_epochs, then stop once patience is exhausted.
            # The run only extends toward max_epochs (150) while it keeps improving.
            if epoch >= args.min_epochs and epochs_no_improve >= args.patience:
                stopped_early = True
                print(
                    f"Early stopping at epoch {epoch}: no val_psnr improvement for "
                    f"{epochs_no_improve} epochs (>= patience {args.patience}). "
                    f"Best val_psnr={best_val_psnr:.2f} @ epoch {best_epoch}."
                )
                break

    total_train_s = time.perf_counter() - train_start

    # Restore the best generator for the held-out test evaluation.
    best_ckpt_path = os.path.join(args.output_dir, "best_checkpoint.pt")
    if os.path.isfile(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        generator.load_state_dict(ckpt["generator"])
        print(f"Loaded best checkpoint (epoch {ckpt.get('epoch')}) for test eval.")

    # ----- Final held-out test evaluation (the cross-model comparison set) ---
    test_metrics = None
    if test_loader is not None:
        test_metrics = evaluate_split(generator, test_loader, device, criterion_l1)
        print(
            f"TEST | L1={test_metrics['l1']:.4f} PSNR={test_metrics['psnr']:.2f} "
            f"SSIM={test_metrics['ssim']:.3f} (n={test_metrics['n_images']})"
        )

    summary = cc.resource_summary(
        device, "cwgan-gp", n_params_g + n_params_c, args.image_size,
        extra={
            "param_count_generator": n_params_g,
            "param_count_critic": n_params_c,
            "max_epochs": args.epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "epochs_completed": completed_epochs,
            "stopped_early": stopped_early,
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "n_critic": args.n_critic,
            "train_wall_s": round(total_train_s, 2),
            "train_peak_vram_mb": round(train_stats.get("peak_vram_mb", float("nan")), 1),
            "best_val_psnr": best_val_psnr,
            "test_metrics": test_metrics,
        },
    )
    cc.write_json(os.path.join(args.output_dir, "resource_summary.json"), summary)
    print(f"Done. Summary -> {os.path.join(args.output_dir, 'resource_summary.json')}")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Conditional WGAN-GP colorization on Places365 subset.")
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--manifest-dir", type=str, default="./subset",
                   help="Directory with train.txt / val.txt / test.txt from make_subset.py.")
    p.add_argument("--output-dir", type=str, default="./runs/wgan_gp")
    p.add_argument("--image-size", type=int, default=cc.DEFAULT_IMAGE_SIZE)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=150,
                   help="Maximum epochs (hard cap). Training only reaches this if it "
                        "keeps improving; early stopping usually ends it sooner.")
    p.add_argument("--min-epochs", type=int, default=100,
                   help="Always train at least this many epochs before early stopping "
                        "is allowed to trigger.")
    p.add_argument("--patience", type=int, default=15,
                   help="Stop if val PSNR does not improve for this many consecutive "
                        "epochs (only checked after --min-epochs).")
    p.add_argument("--min-delta", type=float, default=0.0,
                   help="Minimum val PSNR gain (dB) to count as an improvement.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.9)
    p.add_argument("--n-critic", type=int, default=5,
                   help="Critic updates per generator update (WGAN-GP).")
    p.add_argument("--lambda-gp", type=float, default=10.0,
                   help="Gradient-penalty weight.")
    p.add_argument("--lambda-l1", type=float, default=100.0,
                   help="L1(ab) reconstruction weight on the generator.")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
