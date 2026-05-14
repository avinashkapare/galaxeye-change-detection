import os
import yaml
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
import tifffile

from dataset import ChangeDetectionDataset
from model import build_model
from losses import ComboLoss
from metrics import MetricTracker


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def estimate_pos_weight(data_dir, max_pos_weight=12.0):
    mask_paths = list((Path(data_dir) / "train" / "target").glob("*.tif"))
    pos, neg = 0, 0

    for p in mask_paths:
        mask = tifffile.imread(str(p))
        if mask.ndim == 3:
            mask = mask[..., 0]
        binary = ((mask == 2) | (mask == 3)).astype(np.uint8)
        pos += int(binary.sum())
        neg += int(binary.size - binary.sum())

    if pos == 0:
        return None

    value = min(neg / max(pos, 1), max_pos_weight)
    return torch.tensor([value], dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0

    for images, masks, _ in tqdm(loader, desc="Training"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(model, loader, criterion, device, threshold):
    model.eval()
    total_loss = 0.0
    tracker = MetricTracker()

    for images, masks, _ in tqdm(loader, desc="Validation"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += loss.item()
        tracker.update(logits.detach().cpu(), masks.detach().cpu(), threshold)

    metrics = tracker.compute()
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    print("GPU count:", torch.cuda.device_count())

    os.makedirs(config["save_dir"], exist_ok=True)

    train_dataset = ChangeDetectionDataset(config["data_dir"], "train", config["img_size"], augment=True)
    val_dataset = ChangeDetectionDataset(config["data_dir"], "val", config["img_size"], augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=True
    )

    model = build_model(
        architecture=config["model"]["architecture"],
        encoder=config["model"]["encoder"],
        encoder_weights=config["model"]["encoder_weights"],
        in_channels=config["model"]["in_channels"],
        classes=config["model"]["classes"]
    )

    model = model.to(device)

    if torch.cuda.device_count() > 1:
        print("Using DataParallel")
        model = torch.nn.DataParallel(model)

    pos_weight = None
    if config["loss"].get("use_pos_weight", False):
        pos_weight = estimate_pos_weight(config["data_dir"], config["loss"]["max_pos_weight"])
        if pos_weight is not None:
            pos_weight = pos_weight.to(device)
            print("Using BCE pos_weight:", pos_weight.item())

    criterion = ComboLoss(
        bce_weight=config["loss"]["bce_weight"],
        dice_weight=config["loss"]["dice_weight"],
        focal_tversky_weight=config["loss"]["focal_tversky_weight"],
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"],
        eta_min=1e-6
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    best_f1 = 0.0
    no_improve = 0
    patience = config.get("patience", 7)

    for epoch in range(config["epochs"]):
        print(f"\nEpoch {epoch + 1}/{config['epochs']}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_metrics = validate(model, val_loader, criterion, device, config["threshold"])
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f}")
        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"IoU: {val_metrics['iou']:.4f} | "
            f"Precision: {val_metrics['precision']:.4f} | "
            f"Recall: {val_metrics['recall']:.4f} | "
            f"F1: {val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            no_improve = 0
            save_path = os.path.join(config["save_dir"], "best_model.pth")

            state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            torch.save(state, save_path)
            print("Saved best model:", save_path)
        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{patience}")

        if no_improve >= patience:
            print("Early stopping triggered.")
            break

    print("\nBest Validation F1:", best_f1)


if __name__ == "__main__":
    main()
