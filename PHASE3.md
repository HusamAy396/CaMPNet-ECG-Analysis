# Phase 3 — real MIMIC-IV-ECG evaluation

Status: NOT RUN. The supplied archive contains synthetic outputs only; this package adds a real-data execution entry point, not real results.

Run from the repository root on a GPU machine with authorized access to the ICD labels. Use a fresh environment and download the real subset:

```bash
pip install -r requirements.txt
python scripts/download_subset.py --out data/mimic-iv-ecg --n 10000 --labels-csv data/records_w_diag_icd10.csv
python scripts/run_phase3_real.py --ecg-dir data/mimic-iv-ecg --labels-csv data/records_w_diag_icd10.csv --max-records 10000
```

The script uses the existing CaMPNet architecture (768 dimensions, 6 layers, 8 heads), 30 epoch maximum, batch size 16, seed 42. It refuses missing input files and failed waveform reads, and exports aggregate evidence only after all comparisons complete. A GPU with sufficient memory is recommended; batch size may need adjustment. Raw ECG, labels, patient-level metadata, checkpoints and individual attention plots stay local. Review aggregate outputs for disclosure risk and applicable data-use terms before committing.

```bash
git add configs/phase3_real.yaml scripts/run_phase3_real.py PHASE3.md .gitignore results/phase3_real/
git commit -m "Evaluate CaMPNet on real ICD-labelled MIMIC subset"
git push
```

Do not report synthetic metrics as real, and do not claim completion before the real run succeeds. The existing ECG-level split and shifted-date limitations remain. The archive's smoke outputs are retained separately.
