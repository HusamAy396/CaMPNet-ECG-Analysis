# CaMPNet — Cardiovascular ECG Analysis

An implementation of the CaMPNet architecture proposed by Yang et al. in *Multimodal Transformer–Based Electrocardiogram Analysis for Cardiovascular Comorbidity Detection* (2026).

The project investigates multimodal ECG classification by combining raw ECG signals and structured medical measurements using a cross-attention transformer architecture.

## Dataset

The model was trained and evaluated using MIMIC-IV-ECG v1.0.

- Selected recordings: 50,000
- Usable recordings: 49,606
- Unique patients: 35,228
- ECG channels: 12
- Sampling frequency: 500 Hz

Patient-level splitting was applied to prevent data leakage between training, validation and test sets.

## Methodology

- ECG preprocessing and normalization
- Structured medical feature extraction
- Multimodal cross-attention fusion
- Transformer-based classification
- Weighted binary cross-entropy
- Early stopping and learning rate scheduling
- Internal and temporal holdout evaluation

## Results

| Metric | Internal Test | Temporal Holdout |
|---|---:|---:|
| AUROC | 0.8414 | 0.8597 |
| AUPRC | 0.3867 | 0.3860 |
| Accuracy | 96.46% | 96.27% |
| F1-score | 0.2810 | 0.2846 |
| Recall | 0.3831 | 0.3880 |

The model was trained on an NVIDIA RTX 4050 for 25 epochs, with the best checkpoint selected at epoch 20.

## Repository Structure

| Directory | Description |
|---|---|
| `campnet/` | Model architecture, preprocessing, training and evaluation |
| `configs/` | Experiment configurations |
| `scripts/` | Data preparation utilities |
| `serving/` | Model-serving implementation |
| `results/phase3_local_reports/` | Experimental results, figures and technical report |

## Installation

```bash
pip install -r requirements.txt
```

Open `CaMPNet_Phase3_local_reduced.ipynb` to reproduce the Phase 3 experiment using a local copy of MIMIC-IV-ECG and a CUDA-enabled PyTorch environment.

## Limitations

This experiment uses report-derived proxy labels rather than clinical ICD-10 diagnoses. Separate baseline training was deferred due to computational constraints. Consequently, the results are not directly comparable to the original paper's clinical evaluation.

## References

- Yang et al. (2026). Multimodal Transformer–Based Electrocardiogram Analysis for Cardiovascular Comorbidity Detection. JMIR Formative Research, 10, e80815.
- [MIMIC-IV-ECG v1.0](https://physionet.org/content/mimic-iv-ecg/1.0/)

Raw patient data and trained model checkpoints are not included in this repository.
