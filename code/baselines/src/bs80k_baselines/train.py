"""Train one baseline on the training cases of the paper's split, select the epoch on the validation cases, evaluate on the test cases.

    uv run python -m bs80k_baselines.train --config configs/bone_segnet.json
    uv run python -m bs80k_baselines.train --config configs/bone_segnet.json --max-cases 8 --epochs 2    (smoke test, writes to a temp folder)

Resumable: <output_dir>/last.pt holds the model, optimizer, scheduler, epoch and best score, and a rerun continues from it. Every epoch is
appended to <output_dir>/log.csv with its duration, and the projected total is printed after the first epoch. The validation score is the
mean of the benign and malignant lesion-bearing Dice on whole validation views; the test split is only read after training.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[3])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from paths_bridge import load_paths, resolve_path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ViewDataset, load_fold, load_split, manual_views, manual_views_from_folds
from .evaluate import evaluate_items, skeleton_rows, write_rows
from .metrics import lesion_bearing_dice, table_five_summary
from .models import build

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]


def save_checkpoint(state: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp.pt")
    torch.save(state, temporary)
    temporary.replace(path)


def make_augment(name: str | None):
    """Augmentations of the original training code (bone-segnet/trainnet.py)."""
    if name == "bone_segnet":
        return A.Compose([A.HorizontalFlip(p=0.5), A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_REFLECT),
                          A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.15, rotate_limit=12, p=0.4, border_mode=cv2.BORDER_REFLECT)])
    return None


def make_optimizer(parameters, spec: dict):
    if spec["name"] == "adamw":
        return torch.optim.AdamW(parameters, lr=spec["lr"], betas=tuple(spec["betas"]), eps=1e-8, weight_decay=spec["weight_decay"])
    if spec["name"] == "sgd":
        return torch.optim.SGD(parameters, lr=spec["lr"], momentum=spec["momentum"], weight_decay=spec["weight_decay"])
    raise ValueError(spec["name"])


def make_scheduler(optimizer, spec: dict, epochs: int, steps_per_epoch: int):
    if spec["name"] == "cosine":  # stepped once per epoch
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=spec["eta_min"]), False
    if spec["name"] == "poly":  # stepped once per iteration, lr * (1 - iteration / total) ** power
        total = epochs * steps_per_epoch
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (1.0 - min(step, total) / total) ** spec["power"]), True
    raise ValueError(spec["name"])


def restore_scheduler(scheduler, saved: dict, epochs: int, completed: int) -> None:
    """Keep the completed epochs when extending a cosine schedule past its original end."""
    scheduler.load_state_dict(saved)
    if not isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR) or epochs <= scheduler.T_max:
        return
    if scheduler.last_epoch != completed:
        raise ValueError("Checkpoint and cosine scheduler disagree on completed epochs")
    scheduler.T_max = epochs
    scale = (1 + math.cos(math.pi * completed / epochs)) / 2
    rates = [scheduler.eta_min + (base - scheduler.eta_min) * scale for base in scheduler.base_lrs]
    for group, rate in zip(scheduler.optimizer.param_groups, rates, strict=True):
        group["lr"] = rate
    scheduler.load_state_dict({"_last_lr": rates})
    print(f"Extended cosine schedule from {saved['T_max']} to {epochs} epochs, next LR {rates}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, help="cases per split, for a smoke test")
    parser.add_argument("--epochs", type=int, help="override the number of epochs, for a smoke test")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fold", type=int, help="camera-ready fold (datasets/folds/folds-261114.json); without it the earlier single split is used")
    parser.add_argument("--seed", type=int, help="override the seed of the config")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    paths = {key: resolve_path(value, PATHS) for key, value in cfg["paths"].items()}
    train_cfg = cfg["train"]
    seed = args.seed if args.seed is not None else train_cfg["seed"]
    out_dir = args.output_dir or (paths["output_dir"] / f"fold_{args.fold}-seed_{seed}" if args.fold is not None else paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or train_cfg["epochs"]
    train_cfg = {**train_cfg, "seed": seed}
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = train_cfg["amp"] and device.type == "cuda"

    full_split = (load_fold(paths["manifest"], paths["fold_table"], args.fold) if args.fold is not None
                  else load_split(paths["manifest"]))
    split = {name: items[: args.max_cases] for name, items in full_split.items()}
    if args.fold is None and args.max_cases is None:
        sizes = {key: len(items) for key, items in split.items()}
        if sizes != {"train": 2340, "validation": 292, "test": 293}:
            raise ValueError(f"Unexpected MAUF-Net split: {sizes}")
        print("Original MAUF-Net split", sizes, flush=True)
    data_cfg = cfg["data"]
    manual_bone_views = None
    if cfg.get("bone_variant") and (args.fold is not None or data_cfg.get("manual_bone_only")):
        if "patient_folds" not in paths:
            raise KeyError("Joint training on audited folds requires paths.patient_folds in the config.")
        manual_bone_views = manual_views_from_folds(paths["patient_folds"])
    train_set = ViewDataset(paths["dataset_root"], split["train"], cfg["lesion_variant"], tuple(data_cfg["crop"]),
                            data_cfg["lesion_crop_probability"], make_augment(data_cfg.get("augment")), train_cfg["seed"],
                            cfg.get("bone_variant"), manual_bone_views=manual_bone_views)
    loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True, num_workers=data_cfg["num_workers"],
                        pin_memory=device.type == "cuda", drop_last=False, persistent_workers=data_cfg["num_workers"] > 0)

    baseline = build(cfg, PATHS["repositories"])
    baseline.model.to(device)
    baseline.loss.to(device)
    optimizer = make_optimizer(baseline.model.parameters(), train_cfg["optimizer"])
    scheduler, per_iteration = make_scheduler(optimizer, train_cfg["scheduler"], epochs, len(loader))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best, stale = 0, -1.0, 0
    last_path = out_dir / "last.pt"
    if last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=True)
        baseline.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_scheduler(scheduler, state["scheduler"], epochs, state["epoch"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
            if device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        start, best, stale = state["epoch"], state["best"], state["stale"]
        del state
        print(f"resumed at epoch {start}, best validation Dice {best:.4f}")
    log_path = out_dir / "log.csv"
    if not log_path.is_file():
        log_path.write_text("epoch,train_loss,val_benign,val_malignant,val_score,seconds\n", encoding="utf-8")

    if train_cfg.get("patience") and stale >= train_cfg["patience"]:
        start = epochs
    for epoch in range(start, epochs):
        started = time.time()
        baseline.model.train()
        running = 0.0
        for images, masks, views in tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}", unit="batch", leave=False):
            images, masks, views = images.to(device), masks.to(device), views.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = baseline.forward(baseline.model, images, views)
            loss = baseline.loss(logits, masks)
            scaler.scale(loss).backward()
            if train_cfg.get("grad_clip"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(baseline.model.parameters(), train_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            if per_iteration:
                scheduler.step()
            running += loss.item()
        if not per_iteration:
            scheduler.step()

        val = {"benign": float("nan"), "malignant": float("nan")}
        if (epoch + 1) % train_cfg["val_every"] == 0 or epoch + 1 == epochs:
            rows = evaluate_items(baseline, paths["dataset_root"], split["validation"], cfg["lesion_variant"], device, amp, "validation")
            val = lesion_bearing_dice(rows)
            score = float(np.nanmean(list(val.values())))
            if score > best + train_cfg.get("min_delta", 0.0):
                best, stale = score, 0
                save_checkpoint({"model": baseline.model.state_dict(), "epoch": epoch + 1, "score": score}, out_dir / "best.pt")
            else:
                stale += train_cfg["val_every"]
        else:
            score = float("nan")
        seconds = time.time() - started
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{epoch + 1},{running / len(loader):.5f},{val['benign']:.4f},{val['malignant']:.4f},{score:.4f},{seconds:.0f}\n")
        save_checkpoint({"model": baseline.model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                         "epoch": epoch + 1, "best": best, "stale": stale}, last_path)
        if epoch == start:
            print(f"first epoch {seconds:.0f} s, projected total {seconds * (epochs - start) / 3600:.2f} h")
        if train_cfg.get("patience") and stale >= train_cfg["patience"]:
            print("early stopping")
            break

    state = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    baseline.model.load_state_dict(state["model"])
    manual = (manual_bone_views if manual_bone_views is not None
              else (manual_views(paths["manifest"]) if cfg.get("bone_variant") else set()))
    for part in ("test", "holdout") if args.fold is not None else ("test",):
        rows = evaluate_items(baseline, paths["dataset_root"], split[part], cfg["lesion_variant"], device, amp, part)
        write_rows(out_dir / f"{part}_per_image_dice.csv", rows)
        summary = lesion_bearing_dice(rows)
        skeleton = None
        if cfg.get("bone_variant"):
            skeleton_table = skeleton_rows(baseline, paths["dataset_root"], split[part], cfg["bone_variant"], manual, device, amp,
                                          cfg["data"]["bone_regions"])
            write_rows(out_dir / f"{part}_skeleton_dice.csv", skeleton_table)
            skeleton = float(np.mean([r["skeleton_dice"] for r in skeleton_table])) if skeleton_table else None
        # holdout_summary.json has the keys of build_table_compare.py (Table V); test_summary.json keeps the earlier layout
        name = "holdout_summary.json" if part == "holdout" else "test_summary.json"
        content = (table_five_summary(rows, skeleton) | {"best_epoch": state["epoch"], "seed": seed, "fold": args.fold}
                   if part == "holdout" else {"cases": len(split[part]), "best_epoch": state["epoch"], "dice": summary})
        if args.fold is None:
            content.update(table_five_summary(rows, skeleton), seed=seed, split="mauf_net", epochs=epochs)
        temporary = out_dir / f"{name}.tmp.json"
        temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")
        temporary.replace(out_dir / name)
        print(part, len(split[part]), "cases", {key: round(value, 4) for key, value in summary.items()})


if __name__ == "__main__":
    main()
