"""Builds CaMPNet_step_by_step.ipynb (run once; the notebook is shipped in the project)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# CaMPNet replication — step by step

Run the cells **from top to bottom** (Colab: *Runtime → Run all*). Every step prints what it did.

* **Mode A – `synthetic`**: fake ECGs in the exact MIMIC file format. No data access needed. Use it now to prove the pipeline works.
* **Mode B – `open`**: REAL MIMIC-IV-ECG waveforms + measurements (open access, no account). Labels come from the ECG machine's written statements instead of ICD codes (interim, until credentialed access is approved).
* **Mode C – `real`**: MIMIC-IV-ECG waveforms + your own `records_w_diag_icd10.csv` (credentialed) = the paper's labels.

On Colab, first switch on a GPU: *Runtime → Change runtime type → T4 GPU*.
""")

md("## Step 1 — Settings (the only cell you edit)")
code("""
MODE = "synthetic"          # "synthetic", "open" or "real"
N_RECORDS = 10000           # open/real mode: number of ECGs to download and use (10k ≈ 1.2 GB)
TRAIN_ABLATIONS = True      # also train the comparison models (waveform-only, no age/sex, ResNet)

# Paths used on Google Colab (put the files in a folder "campnet" in your Google Drive)
DRIVE_DIR   = "/content/drive/MyDrive/campnet"
PROJECT_ZIP = DRIVE_DIR + "/campnet_replication.zip"
LABELS_CSV  = DRIVE_DIR + "/records_w_diag_icd10.csv"   # real mode only; on your own PC give a local path
""")

md("## Step 2 — Set up the environment")
code("""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules

def run(cmd):
    # run a helper script and show its output live in this notebook (also on Windows/VS Code)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="")
    if p.wait():
        raise RuntimeError(f"command failed (exit code {p.returncode}); the reason is in the output above")
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists("/content/campnet_replication"):
        run(["unzip", "-q", PROJECT_ZIP, "-d", "/content"])
    os.chdir("/content/campnet_replication")
    run([sys.executable, "-m", "pip", "install", "-q", "wfdb", "xgboost", "fastapi",
         "uvicorn", "python-multipart"])
sys.path.insert(0, os.getcwd())

import json, numpy as np, pandas as pd, torch, yaml
import matplotlib.pyplot as plt
from IPython.display import Image, display
from campnet import data_prep, train, evaluate, ablations
from campnet.labels import CLASSES

CONFIG = "configs/smoke.yaml" if MODE == "synthetic" else "configs/colab.yaml"
LABEL_SOURCE = "reports" if MODE == "open" else "icd"
cfg = yaml.safe_load(open(CONFIG))
print("working folder:", os.getcwd())
print("config        :", CONFIG)
print("device        :", "GPU " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (fine for synthetic mode)")
""")

md("""
## Step 3 — Get the data
Synthetic mode generates 600 fake records. Real mode downloads the open MIMIC-IV-ECG files for records that appear in your labels file.
""")
code("""
if MODE == "synthetic":
    if not os.path.exists("data/synthetic/mimic-iv-ecg/record_list.csv"):
        run([sys.executable, "scripts/make_synthetic_mimic.py", "--out", "data/synthetic", "--n", "600"])
    ECG_DIR = "data/synthetic/mimic-iv-ecg"
    LABELS = "data/synthetic/mimic-iv-ecg-ext-icd-labels/records_w_diag_icd10.csv"
elif MODE == "open":
    ECG_DIR, LABELS = "data/mimic-iv-ecg", None
    run([sys.executable, "scripts/download_subset.py", "--out", ECG_DIR, "--n", str(N_RECORDS), "--threads", "16"])
else:
    assert os.path.exists(LABELS_CSV), f"labels file not found at {LABELS_CSV} (see guide, section 3)"
    ECG_DIR, LABELS = "data/mimic-iv-ecg", LABELS_CSV
    run([sys.executable, "scripts/download_subset.py", "--out", ECG_DIR, "--n", str(N_RECORDS),
         "--labels-csv", LABELS, "--threads", "16"])
print("ECG folder:", ECG_DIR)
""")

md("""
## Step 4 — Feature extraction and preprocessing
Builds the 13 labels from ICD-10 codes, computes the 9 machine features, cleans each waveform
(missing → 0, 5,000 samples, per-lead z-score) and makes the splits (newest 10% = temporal test; rest 7:1:1).
""")
code("""
args = ["--ecg-dir", ECG_DIR, "--out-dir", cfg["data_dir"], "--max-records", str(N_RECORDS), "--label-source", LABEL_SOURCE]
if LABELS:
    args += ["--labels-csv", LABELS]
data_prep.main(args)
""")

md("### Look at the data: label frequencies and one ECG")
code("""
tr = pd.read_csv(f"{cfg['data_dir']}/train_meta.csv")
prev = tr[[f"y_{i}" for i in range(13)]].mean().set_axis(CLASSES).sort_values()
X = np.load(f"{cfg['data_dir']}/train_X.npy", mmap_mode="r")
fig, ax = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [1, 2]})
ax[0].barh(prev.index, prev.values * 100, color="#4a78b5"); ax[0].set_xlabel("% of training ECGs")
ax[0].set_title("Label frequency (training set)")
for k, lead in enumerate(["I", "II", "V1"]):
    ax[1].plot(np.asarray(X[0, [0, 1, 6][k]], float)[:2500] - 4 * k, lw=0.7, label=lead)
ax[1].set_title("First 5 s of one preprocessed ECG (leads I, II, V1)"); ax[1].set_yticks([]); ax[1].legend()
plt.tight_layout(); os.makedirs("outputs_figures", exist_ok=True)
plt.savefig("outputs_figures/data_overview.png", dpi=130); plt.show()
""")

md("## Step 5 — Train CaMPNet (the main model)")
code("""
train.train(train.load_config(CONFIG, "campnet"))
""")

md("## Step 6 — Train the comparison models (ablations)")
code("""
RUNS = ["campnet"]
if TRAIN_ABLATIONS:
    for r in ["waveform_only", "no_age_sex", "resnet_ecg"]:
        train.train(train.load_config(CONFIG, r)); RUNS.append(r)
""")

md("## Step 7 — Evaluate everything (test set + temporal test set) and train XGBoost")
code("""
for r in RUNS:
    evaluate.evaluate(__import__("pathlib").Path(cfg["output_dir"]) / r / "best.pt")
ablations.main(["--config", CONFIG])
""")

md("## Step 8 — Results for your slides")
code("""
out = cfg["output_dir"]
comp = pd.read_csv(f"{out}/comparison_table.csv")
test = comp[comp.split == "test"].set_index("model")[["AUC", "AUPRC", "F1", "Recall", "Precision", "Accuracy", "Specificity"]]
display(test.round(3))

fig, ax = plt.subplots(figsize=(10, 4))
test[["AUC", "AUPRC", "F1"]].sort_values("AUC").plot.barh(ax=ax, color=["#4a78b5", "#e08a3c", "#5aa36b"])
ax.set_xlim(0, 1); ax.set_title("Macro metrics on the internal test set"); plt.tight_layout()
plt.savefig("outputs_figures/model_comparison.png", dpi=130); plt.show()
""")
code("""
per = pd.read_csv(f"{out}/campnet/per_label_test.csv").set_index("label")
display(per[["n_pos", "AUC", "AUPRC", "F1", "Recall", "Specificity"]].round(3))
temporal = comp[(comp.split == "temporal") & (comp.model == "campnet")][["AUC", "AUPRC", "F1"]]
print("CaMPNet on the temporal (newest 10%) test set:"); display(temporal.round(3))
sg = pd.read_csv(f"{out}/campnet/subgroups_test.csv")
display(sg.round(3)) if len(sg) else print("No subgroup analysis: age/sex are not in the open data (open mode).")
""")
code("""
h = pd.DataFrame(json.load(open(f"{out}/campnet/history.json")))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(h.epoch, h.train_loss, marker="o"); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot(h.epoch, h.val_auc, marker="o", label="val macro AUC"); ax[1].plot(h.epoch, h.val_score, marker="o", label="selection score")
ax[1].legend(); ax[1].set_xlabel("epoch"); ax[1].set_title("Validation")
plt.tight_layout(); plt.savefig("outputs_figures/training_curves.png", dpi=130); plt.show()
display(Image(f"{out}/campnet/calibration_test.png", width=900))
display(Image(sorted(__import__("glob").glob(f"{out}/campnet/attention_test_*.png"))[0], width=900))
""")

md("## Step 9 — Save your results")
code("""
import shutil
for folder in [out, "outputs_figures"]:
    shutil.make_archive(f"results_{os.path.basename(folder)}", "zip", folder)
if IN_COLAB:
    for z in [f"results_{os.path.basename(out)}.zip", "results_outputs_figures.zip"]:
        shutil.copy(z, DRIVE_DIR)
    print("copied result zips to", DRIVE_DIR)
else:
    print("result zips are in", os.getcwd())
""")

md("""
## Step 10 — Try the web app (serving)
Starts the prediction server. Upload `sample_ecg.csv` (created below), enter age and sex, click **Predict**, then rate the prediction.
""")
code("""
import glob, time
rec = sorted(glob.glob(f"{ECG_DIR}/files/**/*.hea", recursive=True))[0][:-4]
run([sys.executable, "scripts/export_sample_csv.py", "--record", rec, "--out", "sample_ecg.csv"])
env = dict(os.environ, MODEL_CKPT=f"{out}/campnet/best.pt")
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", "8000"], env=env)
time.sleep(8)
if IN_COLAB:
    from google.colab import output, files
    files.download("sample_ecg.csv")
    output.serve_kernel_port_as_window(8000)
else:
    print("open http://localhost:8000 and upload sample_ecg.csv")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": []}}
nbf.write(nb, "CaMPNet_step_by_step.ipynb")
print("wrote CaMPNet_step_by_step.ipynb")
