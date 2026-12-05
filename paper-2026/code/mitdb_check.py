"""R-wave detection of the paper's detector against the expert beat annotations of the
MIT-BIH Arrhythmia Database (48 records, channel 0 = MLII in 45 records, 360 Hz).
Matching window +-150 ms (ANSI/AAMI EC57). Paced records (102, 104, 107, 217) reported apart.

    python mitdb_check.py --data DIR_WITH_MITDB_FILES [--out mitdb_results.csv]
"""
import argparse, csv, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ecg_graph import detect_r, match_peaks

BEATS = set('NLRBAaJSVrFejnE/fQ?')
PACED = {'102', '104', '107', '217'}


def main():
    import wfdb
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='mitdb_results.csv')
    ap.add_argument('--tol', type=float, default=150.0)
    a = ap.parse_args()
    recs = sorted({os.path.basename(p)[:3] for p in glob.glob(os.path.join(a.data, '[12]??.hea'))})
    rows = []
    for rec in recs:
        path = os.path.join(a.data, rec)
        r = wfdb.rdrecord(path, channels=[0]); ann = wfdb.rdann(path, 'atr')
        fs = float(r.fs); sig = r.p_signal[:, 0].astype(float)
        true = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEATS])
        det, _ = detect_r(sig, fs)
        TP, FN, FP, _ = match_peaks(true, np.asarray(det), fs, tol_ms=a.tol)
        se = 100 * TP / (TP + FN); pp = 100 * TP / (TP + FP) if TP + FP else 0
        rows.append([rec, r.sig_name[0], len(true), TP, FN, FP, round(se, 2), round(pp, 2)])
        print(f'{rec} {r.sig_name[0]:5s} beats {len(true):5d}  TP {TP:5d} FN {FN:4d} FP {FP:4d}  Se {se:6.2f}  PPV {pp:6.2f}')
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['record', 'lead', 'beats', 'TP', 'FN', 'FP', 'Se', 'PPV']); w.writerows(rows)
    for name, sel in (('all 48 records', rows), ('44 non-paced records', [x for x in rows if x[0] not in PACED])):
        TP = sum(x[3] for x in sel); FN = sum(x[4] for x in sel); FP = sum(x[5] for x in sel)
        print(f'{name}: beats {TP + FN}, TP {TP}, FN {FN}, FP {FP}, Se {100*TP/(TP+FN):.2f} %, PPV {100*TP/(TP+FP):.2f} %, '
              f'F1 {200*TP/(2*TP+FN+FP):.2f} %')


if __name__ == '__main__':
    main()
