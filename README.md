# Binary Change Detection on EO-SAR Image Pairs

## Project Description
This project performs binary pixel-level change detection on paired pre-event and post-event EO/SAR satellite images.

## Approach
The model uses a 9-channel input: pre-event image, post-event image, and absolute difference image. The segmentation architecture is Unet++ with an EfficientNet-B3 encoder.

## Label Remapping
- Background (0) -> No-Change (0)
- Intact (1) -> No-Change (0)
- Damaged (2) -> Change (1)
- Destroyed (3) -> Change (1)

## Requirements
Install dependencies using:

```bash
pip install -r requirements.txt
```

## Dataset Structure
```text
data/
 ├── train/
 │   ├── pre-event/
 │   ├── post-event/
 │   └── target/
 ├── val/
 │   ├── pre-event/
 │   ├── post-event/
 │   └── target/
 └── test/
     ├── pre-event/
     ├── post-event/
     └── target/
```

## Training
```bash
python train.py
```

## Evaluation
```bash
python eval_tta.py --split val --weights /path/to/best_model.pth
python eval_tta.py --split test --weights /path/to/best_model.pth
```

## Model Weights
Add public Google Drive / Hugging Face link here after uploading `best_model.pth`.

## Results
Fill this table after final evaluation.

| Split | IoU | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Validation | ADD | ADD | ADD | ADD |
| Test | ADD | ADD | ADD | ADD |

## References
- U-Net
- U-Net++
- EfficientNet
- Focal Tversky Loss
- segmentation_models_pytorch
```
