import yaml
import torch
from torch.utils.data import DataLoader

from dataset import ChangeDetectionDataset
from model import build_model
from metrics import MetricTracker


@torch.no_grad()
def evaluate_threshold(split, weights, threshold):
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = ChangeDetectionDataset(config["data_dir"], split, config["img_size"], augment=False)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"])

    model = build_model(
        architecture=config["model"]["architecture"],
        encoder=config["model"]["encoder"],
        encoder_weights=None,
        in_channels=config["model"]["in_channels"],
        classes=1
    ).to(device)

    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    tracker = MetricTracker()
    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        tracker.update(logits.cpu(), masks.cpu(), threshold)

    return tracker.compute()


weights = "/kaggle/working/outputs/best_model.pth"
best_t = 0.5
best_f1 = 0.0

print("Threshold tuning on validation set")
for t in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
    metrics = evaluate_threshold("val", weights, t)
    print(
        f"Threshold {t:.2f} | "
        f"IoU: {metrics['iou']:.4f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )
    if metrics["f1"] > best_f1:
        best_f1 = metrics["f1"]
        best_t = t

print("\nBest threshold:", best_t)
print("Best validation F1:", best_f1)
