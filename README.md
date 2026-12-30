# CaMPNet replication on MIMIC-IV-ECG

This project replicates the method of Yang et al., *Multimodal Transformer–Based Electrocardiogram Analysis for Cardiovascular Comorbidity Detection* (JMIR Form Res 2026;10:e80815). It covers every stage from feature extraction to model building, evaluation and serving.

---

## 1. Getting the data (why your links fail)

You need two datasets, and PhysioNet treats them differently.

| Dataset | Access | What blocks you |
|---|---|---|
| **MIMIC-IV-ECG v1.0** (waveforms + `machine_measurements.csv`) | **Open**: no login, no training | Size: 90 GB unpacked, 33.8 GB zip. Big downloads often fail partway. |
| **MIMIC-IV-ECG-Ext-ICD v1.0.1** (`records_w_diag_icd10.csv`) | **Credentialed** | The file list is hidden until you finish credentialing. A link from your professor won't help, because access belongs to your own account. |

### 1a. Get credentialed access for the labels (do this first, because approval takes time)
1. Create an account at physionet.org and log in.
2. Account → **Credentialing** → apply for credentialed access. As a student, you'll be asked for a **reference/supervisor**. Name your professor, and tell them to expect an email from PhysioNet.
3. Take the free **CITI course "Data or Specimens Only Research"**. When you register on CITI, choose the "Massachusetts Institute of Technology Affiliates" route that PhysioNet describes. Upload the completion report under Account → **Training**.
4. After approval, open the MIMIC-IV-ECG-Ext-ICD project page, scroll to **Files**, and **sign the Data Use Agreement**. Then download `records_w_diag_icd10.csv`. Your account's wget credentials also work:
   `wget --user YOUR_USERNAME --ask-password https://physionet.org/files/mimic-iv-ecg-ext-icd-labels/1.0.1/records_w_diag_icd10.csv`

> Data Use Agreement: every person who handles the labels must be credentialed. Don't email the file to teammates, and don't commit it (or `data/`) to GitHub. `.gitignore` excludes `data/` and `outputs*/`.

### 1b. Download the waveforms without pulling 90 GB
The waveforms are open, so you don't need a login. Download the small CSVs plus a subset of records:

```bash
python scripts/download_subset.py --out data/mimic-iv-ecg --n 20000 \
       --labels-csv data/records_w_diag_icd10.csv      # optional: pick only labelled records
```
This step resumes where it left off and skips files you already have. For the full set, use `wget -r -N -c -np https://physionet.org/files/mimic-iv-ecg/1.0/` (`-c` resumes broken downloads), or download the zip and extract it.

### 1c. While you wait for credentialing
- **Synthetic run (no data needed):** `python run_pipeline.py --config configs/smoke.yaml --synthetic`. This generates fake records laid out exactly like the PhysioNet files, then runs every stage on them. It shows that the code path works.
- **Real data tonight, no credentialing (`MODE = "open"` in the notebook, or `--label-source reports`):** uses the open MIMIC-IV-ECG waveforms and builds interim labels from the machine's ECG statements (`report_0`..`report_17`). AF, SVT/VT, AV block and Normal are read directly. STEMI, unstable angina (ischemia), HCM (LVH), pulmonary hypertension (RVH), mitral disease (left atrial enlargement) and cardiac arrest (VF) are proxies. Heart failure, PE and aortic disease stay 0. The open data has no age or sex. Switch to the ICD labels with `MODE = "real"` once approved.

---

## 2. Running the pipeline

**Easiest:** open `CaMPNet_step_by_step.ipynb` (Google Colab or Jupyter). Set `MODE` in the first cell and run every cell from top to bottom. It covers the data, preprocessing, training, evaluation, the results figures and the web app. `configs/colab.yaml` keeps the paper's architecture but uses a smaller epoch budget for a 10,000-ECG subset on one GPU.

Command-line equivalent:

```bash
pip install -r requirements.txt

# full paper configuration (GPU recommended)
python run_pipeline.py --config configs/default.yaml \
   --ecg-dir data/mimic-iv-ecg \
   --labels-csv data/records_w_diag_icd10.csv \
   [--max-records 50000]          # subset if disk/compute is limited

# serve the trained model (web UI at http://localhost:8000)
MODEL_CKPT=outputs/campnet/best.pt uvicorn serving.app:app --port 8000
```
You can run single stages with `--steps prep|train|eval|ablate` and `--runs campnet,resnet_ecg`, or with the modules directly (`python -m campnet.train --config ... --run campnet`, `python -m campnet.evaluate --ckpt ...`).
To try the UI, export a record with `python scripts/export_sample_csv.py --record <path-without-extension>`.
For Docker, train the model first, then `docker build -t campnet . && docker run -p 8000:8000 campnet`.

### Outputs
- `data/processed/`: split metadata CSVs, float16 waveform caches, and `stats.json`. The train-set feature/age statistics are reused by the server.
- `outputs/<run>/`: `best.pt`, `history.json`, `evaluation.json`, `per_label_{test,temporal}.csv`, `subgroups_test.csv`, `calibration_test.png`, `attention_test_*.png`, `platt.json`
- `outputs/comparison_table.csv`: CaMPNet vs ResNet-ECG vs waveform-only vs XGBoost vs no-age/sex vs features-masked

---

## 3. Paper → code map

| Paper | Where |
|---|---|
| 13 classes from ICD-10, multi-hot | `campnet/labels.py` (`all_diag_all` column) |
| Missing → 0, 5,000 samples (truncate/pad), per-lead z-score | `campnet/signals.py` |
| 9 machine features, train-only standardisation, 0-imputation + validity masks | `campnet/features.py`, `campnet/data_prep.py` |
| Age normalised, sex input | `campnet/data_prep.py` |
| Chronological sort, latest 10% temporal holdout, 7:1:1 random dev split | `campnet/data_prep.py::make_splits` |
| 100 patches × 50 samples → 1D CNN tokens | `model.py::PatchTokenizer` |
| Separate FFNs for structured and age/sex tokens | `model.py::CaMPNet` |
| Cross-attention fusion (struct = Q, patches = K/V, LN + FFN residual) | `model.py::CrossAttentionFusion` |
| [CLS, fusion, patches, meta] + positional encodings, 6 layers × 8 heads, d = 768, CLS head | `model.py` |
| Weighted BCE, pos_weight = (N − n_c)/(n_c + ε) | `train.py` |
| Adaptive optimiser, ReduceLROnPlateau (relative threshold, cooldown), grad clipping, ≤200 epochs, early stopping, best checkpoint | `train.py` |
| Selection metric 0.5·AUC + 0.5·accuracy | `metrics.py::selection_score` |
| Macro AUC/AUPRC/F1/recall/precision/accuracy/specificity | `metrics.py` |
| Platt scaling + calibration curves | `evaluate.py` |
| Sex / age-quartile subgroups, attention maps | `evaluate.py` |
| Ablations: waveform-only, XGBoost on structured features, feature masking at inference, no age/sex; ResNet-ECG baseline | `configs/*.yaml` runs, `baselines.py`, `ablations.py` |
| Online interface: CSV upload + age/sex + optional features → predictions + attention heatmap; 1–5 star rating + experience level stored as JSON | `serving/app.py`, `serving/static/index.html` (SQLite) |

## 4. Assumptions where the paper doesn't give details
State these in your report:
- **ICD-10 codes per class**: the paper doesn't list them, so we use standard prefixes (see `ICD10_PREFIXES`). "Normal" means none of the 12 conditions is coded.
- **The nine features**: RR, PR, P duration, QRS duration, QT, QTc (Bazett), and the P/QRS/T axes, all derived from the fiducial points in `machine_measurements.csv`. The value 29999 is treated as missing.
- **Optimiser and other settings**: AdamW, lr 1e-4, weight decay 0.01, batch size 64, dropout 0.1, plateau factor 0.5 / patience 3, early-stop patience 10. None of these are reported in the paper.
- **Patch-CNN layout, pre-norm encoder, learned positional embeddings**: the paper describes these only at block level.
- **Decision threshold**: F1, accuracy and the other thresholded metrics use 0.5 on the model's sigmoid output. Platt scaling (fitted on the validation set) is used for calibration analysis.
- **Random dev split is per ECG, as in the paper**: one patient can appear in both train and test. A patient-level split would be stricter. Mention this as a limitation.
- **Temporal split**: MIMIC dates are shifted per patient, so the "temporal" holdout is only approximately chronological across patients.
