# Arctic Sea-Ice and Iceberg Detection Using Satellite SAR

Detecting icebergs in Sentinel-1 radar imagery with a CNN classifier and a contrast-based detector,
with an interactive map of detections.

**Live map:** https://mj-codes-web.github.io/arctic-sea-ice-sar/

## What this project does
1. **Classifier:** a small CNN on 75x75 Sentinel-1 patches (HH, HV, HH-HV channels + incidence angle) that separates ships from icebergs (Statoil/C-CORE dataset).
2. **Calibration:** 5-fold cross-validation, temperature scaling checked on 1,604 out-of-fold predictions.
3. **Real scene:** Sentinel-1 IW GRDH over Disko Bay, Greenland (29 Sep 2026): radiometric calibration to sigma0 dB, land/ice masking, georeferencing from the GCP grid, contrast-based candidate detection, chips fed to the ensemble.
4. **Map:** interactive Folium map with detections, an experimental classifier layer, and the excluded regions.

## Results
| Metric (5-fold out-of-fold) | Value |
|---|---|
| ROC AUC | 0.973 |
| Accuracy | 90.8% |
| Brier score | 0.064 |
| Expected calibration error | 0.016 |

Disko Bay scene: 4,217 detections kept, 339 isolated targets scored by the classifier, 758 large bright regions excluded.

Figures are in outputs/figures/.

## Limitations (read before trusting the map)
- The classifier answers only "ship or iceberg?" and has no background class. It was trained on one centred target per patch, from a different region, so on crowded iceberg streams its scores are unreliable. In this scene it is shown only for isolated targets and labelled experimental.
- Detection strength on the map is a heuristic (contrast above local sea level), not a probability.
- There is no ground truth for this scene, so detection accuracy is not measured.
- Very large icebergs (over ~700 m) overflow a 75x75 chip.

## Next steps
Segmentation (U-Net) on full scenes with labelled ice charts, and validation against optical imagery.

## Data
Statoil/C-CORE Iceberg Classifier Challenge (Kaggle), Sentinel-1 scenes from ASF DAAC (Copernicus Sentinel data). Data and model weights are not stored in this repo.
