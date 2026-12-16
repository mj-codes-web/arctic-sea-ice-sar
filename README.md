# Arctic Iceberg Detection in Sentinel-1 SAR

Iceberg detection in Sentinel-1 radar imagery. **Targets are found with a rule-based detector** (radiometric calibration, land masking, contrast thresholding); **a CNN ensemble then classifies isolated targets as ship or iceberg**. Results are shown on an interactive map.

**[Live map: Disko Bay, Greenland, 29 Sep 2026](https://mj-codes-web.github.io/arctic-sea-ice-sar/)**

![Summary](outputs/figures/00_summary.png)

## What it does
1. **Classifier.** A small CNN on 75x75 Sentinel-1 patches (HH, HV, HH-HV channels plus incidence angle) separating ships from icebergs, trained on the Statoil/C-CORE dataset (1,604 patches).
2. **Evaluation and calibration.** 5-fold cross-validation, an ensemble of the 5 models, temperature scaling (fitted T = 0.96, i.e. already well calibrated).
3. **Real scene pipeline.** Sentinel-1 IW GRDH over Disko Bay: radiometric calibration to sigma0 dB, georeferencing from the GCP grid, land and dense-ice masking, contrast-based candidate detection, 75x75 chips scored by the ensemble.
4. **Interactive map.** Detections, an experimental classifier layer, and the excluded regions.

## Results
| Metric (5-fold out-of-fold, 1,604 patches) | Value |
|---|---|
| ROC AUC | 0.971 |
| Accuracy | 90.6% |
| Brier score | 0.067 |
| Expected calibration error | 0.017 |

Disko Bay scene (40 km x 40 km window): 4,217 detections kept, 339 isolated targets scored by the classifier, 758 large bright regions excluded.

## Limitations (please read before trusting the map)
- This is not a trained detection or segmentation model. The CNN only classifies chips around targets found by the rule-based detector, and it was validated on the Kaggle patches, not on the Disko Bay scene.
- The classifier answers only "ship or iceberg?" and has no background class. It was trained on one centred target per patch from a different region. On crowded iceberg streams its scores are unreliable, so the map shows them only for isolated targets, labelled experimental.
- Detection strength on the map is a heuristic (contrast above the local sea level), not a probability.
- There is no ground truth for the Disko Bay scene, so detection accuracy on it is not measured.
- Icebergs larger than about 700 m overflow a 75x75 chip.

## Repository layout
    src/model.py       CNN
    src/data.py        loading, normalisation, dataset
    src/train.py       training and cross-validation
    src/calibrate.py   temperature scaling, calibration error
    src/scene.py       scene calibration, georeferencing, masking, candidate detection
    src/predict.py     ensemble prediction with test-time augmentation
    src/mapping.py     Folium map
    run_disko_bay.py   one-command pipeline for a scene
    notebooks/         the exploratory notebook this was built from
    docs/              the published map (GitHub Pages)

## How to run
    pip install -r requirements.txt
    # 1. Download the Kaggle dataset, then train and calibrate (notebook cells, or src.train.cross_validate)
    # 2. Download a Sentinel-1 IW GRD scene (ASF DAAC), unzip the .SAFE folder
    python run_disko_bay.py --safe path/to/scene.SAFE --lon -51.1 --lat 69.2 --out outputs/run

Trained weights (5 fold models, normalisation stats, temperature) are attached to the [v1.0 release](https://github.com/mj-codes-web/arctic-sea-ice-sar/releases/tag/v1.0): download `model_weights.zip` and unzip it into a `models/` folder. Training data and Sentinel-1 scenes are not stored in this repo (size). Retraining the 5 folds takes about 10 to 15 minutes on a Colab T4 GPU.

## Data
Statoil/C-CORE Iceberg Classifier Challenge (Kaggle). Contains modified Copernicus Sentinel data, retrieved from the ASF DAAC.

## Next steps
Segmentation (U-Net) of sea ice vs open water on full scenes using labelled ice charts, and validation of detections against optical imagery.
