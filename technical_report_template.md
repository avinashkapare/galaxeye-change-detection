# Technical Report: Binary Change Detection on EO-SAR Image Pairs

## 1. Abstract
This project addresses binary pixel-level change detection on paired EO/SAR pre-event and post-event satellite images. A Unet++ model with EfficientNet-B3 encoder was trained using a 9-channel input composed of pre-event, post-event, and absolute-difference images. Labels were remapped from four classes into binary change/no-change masks.

## 2. Literature Survey
Change detection in remote sensing commonly uses Siamese CNNs, U-Net variants, attention-based segmentation networks, and transformer-based fusion methods. U-Net and U-Net++ are widely used for dense prediction because their encoder-decoder structure preserves spatial localization. EfficientNet provides a strong pretrained backbone with good accuracy-efficiency trade-off. Dice and Tversky-based losses are commonly used for imbalanced segmentation where positive pixels are sparse.

## 3. Methodology
The original labels were remapped as 0/1 -> no-change and 2/3 -> change. The input tensor was created by concatenating pre-event image, post-event image, and absolute difference image. The model architecture was Unet++ with EfficientNet-B3 encoder pretrained on ImageNet. BCE, Dice, and Focal Tversky losses were combined to handle class imbalance and false negatives. Training used AdamW, cosine annealing, mixed precision, and early stopping based on validation F1.

## 4. Results
Add final validation and test metrics here:
- Validation IoU:
- Validation Precision:
- Validation Recall:
- Validation F1:
- Test IoU:
- Test Precision:
- Test Recall:
- Test F1:
- Confusion matrices:

## Error Analysis
The model may perform better on validation than test due to scene-level domain shift across disaster events. EO/SAR imagery can vary significantly due to geography, sensor noise, illumination, and damage pattern. False negatives are expected for small, subtle, or noisy damaged regions. False positives may occur in SAR speckle or illumination-change areas.

## 5. Future Work
Future work would explore modality-specific encoders for EO and SAR, attention-based fusion, transformer-based change detection, larger training resolution, stronger geospatial augmentations, and event-aware validation to improve generalization.

## 6. Conclusion
The project provides a reproducible baseline for EO-SAR binary change detection. The approach is compute-aware, uses mandatory label remapping, handles class imbalance, and reports required metrics on validation and test splits.
