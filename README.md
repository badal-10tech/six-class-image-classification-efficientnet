# Six-Class Image Classification with EfficientNetB0

Transfer-learning project (DataMites PRAICP-1005) that classifies photos into 6 categories using TensorFlow/Keras. A small CNN built from scratch is compared with MobileNetV2 and EfficientNetB0, and the best model is fine-tuned.

## Results
Cleaned dataset: 14,009 images, split 9,811 train / 2,096 validation / 2,102 test.

| Model | Val accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| Baseline CNN | 86.26% | 86.16% | 0.8616 |
| MobileNetV2 | 91.94% | 91.63% | 0.9171 |
| EfficientNetB0, frozen base | 92.80% | 92.72% | 0.9282 |
| EfficientNetB0, fine-tuned 30 layers | 93.18% | 93.43% | 0.9351 |
| EfficientNetB0, fine-tuned 100 layers | 93.75% | 93.58% | 0.9365 |
| **Fine-tuned 100 layers + flip averaging (selected)** | **94.13%** | **93.82%** | **0.9388** |

The final model makes 130 errors on 2,102 test images. Most come from two pairs of classes: 2 vs 3 (45 errors) and 0 vs 5 (42 errors). The gain over the earlier 30-layer model is small (about 0.4 points) and close to the variation seen when retraining.

## What the notebook covers
- Data loading and cleaning (20 images with conflicting labels and 5 exact duplicates removed)
- Exploratory analysis and a stratified split
- Near-duplicate check between train and test (5 test images affected, no effect on the score)
- Baseline CNN, MobileNetV2, EfficientNetB0 and fine-tuning
- Flip averaging and ensembling, selected on validation macro F1
- Predictions on new photos

## Project files
```
PRAICP-1005_Complete.ipynb   main notebook with outputs and documentation
requirements.txt
README.md
data/                                   not included (see below)
models/                                 created when the notebook runs, not in the repo
new_photos/                             optional, your own test photos
```

## Dataset
The data is not included. Place it as:
```
data/images.csv      image names and labels 0 to 5
data/images/         the JPEG files
```

## How to run
1. Create an environment (the notebook was run with Python 3.11 and TensorFlow 2.20.0) and install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Put the dataset in `data/` as shown above.
3. Open the notebook and run all cells. The first run downloads the pretrained weights, so it needs internet, and it trains every model, which takes a while on a CPU.
4. Trained models are saved in `models/`. Later runs reload them (set `USE_SAVED_MODELS = False` to retrain).

Two optional switches are near the top of the notebook: `RUN_DEEPER_FT` and `RUN_LARGER` (EfficientNetB3, off by default and not run for the results above).

## Limitations
- The CSV contains only numeric labels. The class names used in the notebook (buildings, forest, glacier, mountain, sea, street) were read from sample images and have not been confirmed by the dataset provider.
- Results come from one split and one training run per model.
- Only one outside photo has been tried, so performance on other sources is untested.
- Some source labels are inconsistent (20 images appeared under two labels).
