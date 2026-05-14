import os
import yaml
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset import ChangeDetectionDataset
from model import build_model


@torch.no_grad()
def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = "/kaggle/working/outputs/prediction_examples"
    os.makedirs(save_dir, exist_ok=True)

    dataset = ChangeDetectionDataset(config["data_dir"], "test", config["img_size"], augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = build_model(
        architecture=config["model"]["architecture"],
        encoder=config["model"]["encoder"],
        encoder_weights=None,
        in_channels=config["model"]["in_channels"],
        classes=1
    ).to(device)

    model.load_state_dict(torch.load("/kaggle/working/outputs/best_model.pth", map_location=device))
    model.eval()

    for i, (image, mask, name) in enumerate(loader):
        if i >= 10:
            break

        image = image.to(device)
        logits = model(image)
        pred = (torch.sigmoid(logits) > config["threshold"]).float()

        img_np = image[0].cpu().permute(1, 2, 0).numpy()
        pre = img_np[:, :, :3]
        post = img_np[:, :, 3:6]
        diff = img_np[:, :, 6:9]
        gt = mask[0, 0].cpu().numpy()
        pr = pred[0, 0].cpu().numpy()

        plt.figure(figsize=(18, 4))
        titles = ["Pre-event", "Post-event", "Abs Diff", "Ground Truth", "Prediction"]
        imgs = [pre, post, diff, gt, pr]

        for j, (title, img) in enumerate(zip(titles, imgs)):
            plt.subplot(1, 5, j + 1)
            if j >= 3:
                plt.imshow(img, cmap="gray")
            else:
                plt.imshow(img)
            plt.title(title)
            plt.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"prediction_{i+1}.png"), dpi=150)
        plt.close()

    print("Saved prediction examples to:", save_dir)


if __name__ == "__main__":
    main()
