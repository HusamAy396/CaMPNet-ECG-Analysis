# CaMPNet Phase 3 — real waveform, report-proxy experiment

Completed CaMPNet training and evaluation on 49,606 usable MIMIC-IV-ECG recordings. This is a reduced-scope experiment, not an ICD-10 replication. Separate waveform-only and ResNet baselines were not completed. `comparison_table.csv` compares the same model with and without structured features at inference.

## Add to existing repository
Extract this ZIP into your project root. The `results/phase3_local_reports/` folder contains aggregate evidence and figures. Review your data-use terms and commit only permitted aggregate results. Do not commit raw ECGs, processed patient-level CSVs/arrays, attention traces, restricted labels, .venv, or checkpoint weights. The checkpoint remains local.

```powershell
git status
git add results/phase3_local_reports/ CaMPNet_Phase3_local_reduced.ipynb PHASE3_RESULTS_README.md
git diff --cached --stat
git commit -m "Add Phase 3 real ECG proxy-label experiment"
git push
```

The reduced notebook documents the final scope; it has not been executed after editing. Do not Run All against existing outputs: retain your trained checkpoint and processed dataset. Use a separate output directory for a new experiment.

The supplied export is preserved for completed CaMPNet results. An incomplete waveform-only config was omitted. Additional figures are derived directly from the export. No patient-level artifacts are included.
