"""Train a small causal ball heatmap on verified recording groups only."""

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from data_prep.train_temporal_detector import recordings
from umpire.annotation_store import source_key
from umpire.flight_net import flight_net, inputs
from umpire.learning import BASE, read


def frames(video, rows, snapshot, *, include_current=False):
    wanted = {int(row["frame"]): row for row in rows}
    decode = {f - i for f in wanted for i in range(3)}
    history = {}
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(max(wanted) + 1):
            if not cap.grab():
                raise ValueError("Early end of recording")
            if i not in decode:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError("Missing decoded frame")
            history[i] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            history = {j: frame for j, frame in history.items() if j >= i - 2}
            if i not in wanted or (i < 2 and not include_current):
                continue
            row = wanted[i]
            path, label = [(snapshot / row[k]).resolve() for k in ("image", "label")]
            if not all(p.is_relative_to(snapshot.resolve()) for p in (path, label)):
                raise ValueError("Invalid snapshot path")
            if (
                source_key(path) != row["sha256"]
                or cv2.mean(cv2.absdiff(cv2.imread(str(path)), image))[0] > 8
            ):
                raise ValueError("Frame does not match annotation")
            target = label.read_text().split()
            if bool(target) == bool(int(row["negative"])) or len(target) not in (0, 5):
                raise ValueError("Expected one verified ball or an empty label")
            h, w = image.shape[:2]
            box = (
                np.array(list(map(float, target[1:]))) * [w, h, w, h]
                if target
                else None
            )
            stack = (
                np.stack([history[i - 2], history[i - 1], history[i]], axis=-1)
                if i >= 2
                else None
            )
            if include_current:
                yield i, stack, box, image
            else:
                yield i, stack, box
    finally:
        cap.release()


def examples(image, box, rng, count=8, side=128):
    h, w = image.shape[:2]
    for _ in range(count):
        scale = rng.uniform(0.27, 0.66)
        angle = rng.uniform(-35, 35)
        if box is None:
            center = rng.uniform([w * 0.14, h * 0.21], [w * 0.86, h * 0.79])
            diameter = 0.0
        else:
            center = box[:2]
            diameter = math.sqrt(box[2] * box[3])
            scale = float(np.clip(scale, 3.5 / diameter, 19 / diameter))
        xy = rng.uniform(0.18, 0.82, 2) * side
        affine = cv2.getRotationMatrix2D(tuple(center), angle, scale)
        affine[:, 2] += xy - center
        patch = cv2.warpAffine(
            image, affine, (side, side), borderMode=cv2.BORDER_REFLECT_101
        )
        if rng.random() < 0.35:
            patch = cv2.GaussianBlur(patch, (3, 3), rng.uniform(0.3, 0.95))
        yield patch, [*xy, diameter * scale]


def train(root, output, epochs=32, seed=38):
    if output.exists():
        raise FileExistsError(output)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    snapshot = root / "datasets/ball_master/versions/verified_347_20261215"
    manifest = snapshot / "manifest.csv"
    lineage = read(BASE.with_suffix(".training.json"))
    groups = recordings(root, manifest, lineage)
    dataset = []
    for path, rows in groups.items():
        for _, image, box in frames(path, rows, snapshot):
            dataset.extend(examples(image, box, rng))
        print(path.name, len(dataset), "crops so far", flush=True)
    patches, labels = zip(*dataset)
    x = torch.as_tensor(np.stack(patches), device=device).permute(0, 3, 1, 2)
    y = torch.tensor(np.array(labels), device=device, dtype=torch.float32)
    net = flight_net().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    axis = torch.arange(32, device=device, dtype=torch.float32) * 4
    for epoch in range(epochs):
        losses = []
        for indices in torch.randperm(len(dataset), device=device).split(48):
            b = len(indices)
            t = y[indices]
            patch = x[indices].float() / 255
            flip = torch.rand(b, 1, 1, 1, device=device) < 0.5
            patch = torch.where(flip, patch.flip(3), patch)
            tx = torch.where(flip.flatten(), 127 - t[:, 0], t[:, 0])
            # Simulate camera jitter, duplicate exposures, day/night lighting
            # and the opposite ball contrast without moving the target frame.
            if random.random() < 0.4:
                patch[:, :2] = patch[:, :2].roll(
                    (random.randint(-2, 2), random.randint(-2, 2)), (2, 3)
                )
            if random.random() < 0.18:
                patch[:, 1] = patch[:, 2]
            if random.random() < 0.3:
                patch = 1 - patch
            jitter = torch.rand(b, 2, 1, 1, device=device)
            patch = (
                patch * (0.68 + 0.62 * jitter[:, :1]) + 0.28 * jitter[:, 1:] - 0.14
            ).clamp(0, 1)
            dist = (axis[None, None, :] - tx[:, None, None]) ** 2 + (
                axis[None, :, None] - t[:, 1, None, None]
            ) ** 2
            positive = (t[:, 2] > 0)[:, None, None]
            core = (dist == dist.amin((1, 2), keepdim=True)) & positive
            halo = (
                torch.exp(-dist / (2 * (t[:, 2, None, None] * 0.32 + 1.5) ** 2))
                * positive
            )
            pred = net(inputs(patch))
            logit = pred[:, 0]
            prob = logit.sigmoid()
            loss = torch.where(
                core,
                F.softplus(-logit) * (1 - prob) ** 2,
                F.softplus(logit) * prob**2 * (1 - halo) ** 4,
            )
            size_loss = F.smooth_l1_loss(
                pred[:, 1],
                (t[:, 2].clamp(min=1) / 8).log()[:, None, None].expand_as(logit),
                reduction="none",
            )
            loss = (loss + 0.3 * size_loss * core).sum() / b
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        if epoch == 0 or (epoch + 1) % 4 == 0:
            print(epoch + 1, round(torch.stack(losses).mean().item(), 5), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), output)
    info = {
        "version": 1,
        "epochs": epochs,
        "seed": seed,
        "sha256": source_key(output),
        "device": device,
        "training_sources": sorted(source_key(p) for p in groups),
        "manifest": source_key(manifest),
        "training_crops": len(dataset),
        "ball_frames": int((y[:, 2] > 0).sum()) // 8,
        "empty_frames": int((y[:, 2] == 0).sum()) // 8,
        "approved": False,
    }
    output.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    train(args.root, args.output, args.epochs)
