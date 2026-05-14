import yaml
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ChangeDetectionDataset
from model import build_model
from metrics import MetricTracker


def predict_tta(model, images):
    logits1 = model(images)

    images_h = torch.flip(images, dims=[3])
    logits_h = torch.flip(model(images_h), dims=[3])

    images_v = torch.flip(images, dims=[2])
    logits_v = torch.flip(model(images_v), dims=[2])

    return (logits1 + logits_h + logits_v) / 3.0


@torch.no_grad()
def evaluate(split, weights):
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

    for images, masks, _ in tqdm(loader, desc=f"Evaluating {split} with TTA"):
        images = images.to(device)
        masks = masks.to(device)

        logits = predict_tta(model, images)
        tracker.update(logits.cpu(), masks.cpu(), config["threshold"])

    metrics = tracker.compute()

    print(f"\nResults on {split.upper()} with TTA:")
    print(f"IoU       : {metrics['iou']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1 Score  : {metrics['f1']:.4f}")

    print("\nConfusion Matrix:")
    print("[[TN, FP],")
    print(" [FN, TP]]")
    print([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--weights", type=str, default="/kaggle/working/outputs/best_model.pth")
    args = parser.parse_args()
    evaluate(args.split, args.weights)
