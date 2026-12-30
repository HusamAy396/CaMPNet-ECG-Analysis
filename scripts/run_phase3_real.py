"""Run the real ICD-labelled experiment and export aggregate evidence only."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ecg-dir', type=Path, required=True)
    p.add_argument('--labels-csv', type=Path, required=True)
    p.add_argument('--max-records', type=int, default=10000)
    a = p.parse_args()
    if a.max_records < 100: p.error('Use at least 100 records for this experiment.')
    ecg, labels = a.ecg_dir.resolve(), a.labels_csv.resolve()
    if any('synthetic' in str(x).lower() for x in (ecg, labels)): p.error('Synthetic inputs are not allowed.')
    for f in (ecg/'record_list.csv', ecg/'machine_measurements.csv', labels):
        if not f.is_file(): p.error(f'Missing required real-data input: {f}')
    import os
    os.chdir(ROOT)
    cfg_path = Path('configs/phase3_real.yaml')
    cfg = yaml.safe_load(cfg_path.read_text())
    data, out = Path(cfg['data_dir']), Path(cfg['output_dir'])
    if data.exists() or out.exists(): p.error('Move existing Phase 3 data/output directories aside before starting a fresh run.')
    evidence = Path('results/phase3_real')
    if evidence.exists(): p.error('Move existing evidence directory aside before starting a fresh run.')
    def run(*extra):
        subprocess.run([sys.executable,'run_pipeline.py','--config',str(cfg_path),*extra],check=True)
    run('--steps','prep','--ecg-dir',str(ecg),'--labels-csv',str(labels),'--label-source','icd','--max-records',str(a.max_records))
    stats=json.loads((data/'stats.json').read_text())
    assert stats['label_source']=='icd'
    splits={}
    for s in ('train','val','test','temporal'):
        m=pd.read_csv(data/f'{s}_meta.csv')
        if m.empty or not m.wave_ok.all(): raise RuntimeError(f'{s}: empty split or unreadable waveform; repair dataset before training.')
        splits[s]={'n':len(m),'positive_counts':{c:int(m[f'y_{i}'].sum()) for i,c in enumerate(stats['classes'])}}
    run('--steps','train,eval,ablate')
    expected=[*cfg['runs'],'xgboost_structured']
    for r in expected:
        for f in ('evaluation.json','per_label_test.csv','per_label_temporal.csv'):
            if not (out/r/f).is_file(): raise RuntimeError(f'Missing output: {r}/{f}')
    evidence.mkdir(parents=True)
    import shutil
    shutil.copy2(cfg_path,evidence/'config.yaml')
    shutil.copy2(out/'comparison_table.csv',evidence/'comparison_table.csv')
    for r in expected:
        dest=evidence/r; dest.mkdir()
        for f in ('evaluation.json','per_label_test.csv','per_label_temporal.csv','history.json','calibration_test.png'):
            src=out/r/f
            if src.exists(): shutil.copy2(src,dest/f)
    manifest={'status':'completed','dataset':'MIMIC-IV-ECG v1.0','label_source':'ICD-10 (user-supplied credentialed file)','requested_max_records':a.max_records,'splits':splits,'seed':cfg['seed'],'config_sha256':hashlib.sha256(cfg_path.read_bytes()).hexdigest(),'models':expected,'limitations':['Input origin must be confirmed by the operator; filename checks are not authentication.','ECG-level random split can overlap patients.','Dates are shifted per patient.']}
    (evidence/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Aggregate evidence saved to',evidence)

if __name__=='__main__': main()
