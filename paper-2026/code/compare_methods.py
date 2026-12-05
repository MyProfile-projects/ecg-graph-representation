"""Comparison of the state graph with baseline representations.

Every recording is cut into non-overlapping windows (rest: 30 s after the start to 5 s
before the table rise; tilt: 15-275 s after the rise).  For every pair of windows of one
subject a distance is computed in each representation.  The task: tell pairs taken
from different phases from pairs taken within one phase.  Metric: AUC per subject
(Mann-Whitney), summarised over the 20 subjects; methods compared by the paired
Wilcoxon test.  The heart-rate-matched analysis keeps only pairs whose mean heart
rates differ by less than 3 beats per minute, where interval indices are blind by
construction.

    python compare_methods.py --data DIR_TILT --out results_compare [--win 30 60]
"""
import argparse, glob, json, os, sys, itertools
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ecg_graph as eg
from ecg_graph import SEED, CH_TILT, cluster, detect_r, detect_pt, read_with_marks, phase_bounds, nn_mask

N_HARM = 6


# ---------------------------------------------------------------- per-cycle features
def cycle_table(path):
    sig, fs, marks = read_with_marks(path)
    p1e, p2b = phase_bounds(marks)
    bad, hf = eg.bad_mask(sig, fs)
    r, _ = detect_r(sig, fs)
    P, T, _, _ = detect_pt(sig, r, fs)
    b0, b1 = int(round(0.080 * fs)), int(round(0.050 * fs))
    iso = np.array([sig[max(0, k - b0):max(1, k - b1)].mean() for k in r])
    a, b, st = int(0.25 * fs), int(0.45 * fs), int(0.02 * fs)
    rr_all = np.diff(r) / fs
    nn_ok = np.r_[nn_mask(rr_all), False]          # per cycle i: interval r[i] -> r[i+1] accepted
    rows = []
    for i in range(len(r) - 1):
        i0, i1 = r[i], r[i + 1]; d = (i1 - i0) / fs
        if d < 0.3 or d > 2.0 or bad[i0:i1].any():
            continue
        if i0 - a < 0 or i0 + b >= len(hf) or bad[i0 - a:i0 + b].any():
            continue
        Tt, a0, ak, bk = eg.fourier_vec(hf[i0:i1], fs, N_HARM)
        w = hf[i0 - a:i0 + b]; win = w[::st] - w[:int(0.05 * fs)].mean()
        rows.append(dict(
            i=i, t=i0 / fs, rr=d, nn=bool(nn_ok[i]),
            four=np.concatenate(([Tt, a0], ak, bk)), win=win,
            pamp=sig[P[i]] - iso[i] if P[i] > 0 else np.nan,
            ramp=sig[i0] - iso[i],
            tamp=sig[T[i]] - iso[i] if T[i] > 0 else np.nan,
            pr=(i0 - P[i]) / fs * 1000 if P[i] > 0 else np.nan,
            rt=(T[i] - i0) / fs * 1000 if T[i] > 0 else np.nan))
    return rows, p1e, p2b


def windows(tt, p1e, p2b, W):
    out = []
    for ph, (lo, hi) in ((0, (30.0, p1e - 5.0)), (1, (p2b + 15.0, p2b + 275.0))):
        n = int((hi - lo) // W)
        for k in range(n):
            out.append((ph, (tt >= lo + k * W) & (tt < lo + (k + 1) * W)))
    return out


# ---------------------------------------------------------------- representations
def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def occ(lab, m, n):
    x = lab[m]
    return np.bincount(x, minlength=n) / max(len(x), 1)


def pair_occ(lab, m, n):
    idx = np.where(m)[0]
    M = np.zeros((n, n))
    for i, j in zip(idx[:-1], idx[1:]):
        if j == i + 1:
            M[lab[i], lab[j]] += 1
    s = M.sum()
    return (M / s).ravel() if s else M.ravel()


def symbolic(rr, lo, hi):
    """Porta's symbolic dynamics: 6 uniform levels, words of 3, classes 0V/1V/2LV/2UV."""
    if len(rr) < 4 or hi <= lo:
        return np.full(4, 0.25)
    s = np.clip(((rr - lo) / (hi - lo) * 6).astype(int), 0, 5)
    cnt = np.zeros(4)
    for a, b, c in zip(s[:-2], s[1:-1], s[2:]):
        d1, d2 = b - a, c - b
        if d1 == 0 and d2 == 0: cnt[0] += 1
        elif d1 == 0 or d2 == 0: cnt[1] += 1
        elif np.sign(d1) == np.sign(d2): cnt[2] += 1
        else: cnt[3] += 1
    return cnt / cnt.sum()


def hrv_vec(rr, idx):
    """HR, SDNN, RMSSD, pNN50 from accepted NN intervals; successive differences are
    taken only between intervals that are adjacent in the recording (idx = cycle number)."""
    if len(rr) < 5:
        return np.full(4, np.nan)
    adj = np.diff(idx) == 1
    d = (np.diff(rr) * 1000)[adj]
    if len(d) < 3:
        return np.full(4, np.nan)
    return np.array([60.0 / np.median(rr), np.std(rr * 1000, ddof=1),
                     np.sqrt(np.mean(d ** 2)), 100.0 * np.mean(np.abs(d) > 50)])


def zdist(F):
    """Euclidean distances between rows of F after z-scoring the columns (NaN columns dropped)."""
    F = F[:, ~np.isnan(F).any(0)]
    if F.shape[1] == 0:
        return None
    Z = (F - F.mean(0)) / (F.std(0) + 1e-12)
    return lambda i, j: float(np.linalg.norm(Z[i] - Z[j]))


METHODS = ['graph', 'graph_noT', 'graph_window', 'graph_transitions',
           'hrv', 'hr_only', 'symbolic_rr', 'template', 'wave_features']


def subject_distances(rows, p1e, p2b, W, seed=SEED, cl_kw=None):
    cl_kw = cl_kw or dict(n_neurons=30, merge_frac=0.18, min_size=15)
    tt = np.array([r['t'] for r in rows])
    wins = windows(tt, p1e, p2b, W)
    sel = np.zeros(len(tt), bool)
    for _, m in wins:
        sel |= m
    X = np.array([r['four'] for r in rows]); Xw = np.array([r['win'] for r in rows])
    labs = {}
    for name, F in (('graph', X), ('graph_noT', X[:, 1:]), ('graph_window', Xw)):
        lab = np.full(len(tt), -1)
        C, l = cluster(F[sel], seed=seed, **cl_kw)
        lab[sel] = l; labs[name] = (lab, len(C))
    rr = np.array([r['rr'] for r in rows]); nn = np.array([r['nn'] for r in rows])
    cid = np.array([r['i'] for r in rows])
    lo, hi = np.percentile(rr[sel & nn], [1, 99])
    feats = {}
    feats['hrv'] = np.array([hrv_vec(rr[m & nn], cid[m & nn]) for _, m in wins])
    feats['wave_features'] = np.array([[np.nanmean([rows[i][k] for i in np.where(m)[0]])
                                        for k in ('pamp', 'ramp', 'tamp', 'pr', 'rt')] for _, m in wins])
    tmpl = np.array([np.median(Xw[m], axis=0) for _, m in wins])
    sym = [symbolic(rr[m & nn], lo, hi) for _, m in wins]
    occs = {k: [occ(v[0], m, v[1]) for _, m in wins] for k, v in labs.items()}
    pocc = [pair_occ(labs['graph'][0], m, labs['graph'][1]) for _, m in wins]
    dh = zdist(feats['hrv']); dw = zdist(feats['wave_features'])
    hr = feats['hrv'][:, 0]
    ctr = np.array([tt[m].mean() if m.any() else np.nan for _, m in wins])
    out = []
    for i, j in itertools.combinations(range(len(wins)), 2):
        d = dict(cross=int(wins[i][0] != wins[j][0]), dhr=abs(hr[i] - hr[j]), gap=abs(ctr[i] - ctr[j]))
        d['graph'] = tv(occs['graph'][i], occs['graph'][j])
        d['graph_noT'] = tv(occs['graph_noT'][i], occs['graph_noT'][j])
        d['graph_window'] = tv(occs['graph_window'][i], occs['graph_window'][j])
        d['graph_transitions'] = tv(pocc[i], pocc[j])
        d['hrv'] = dh(i, j) if dh else np.nan
        d['hr_only'] = d['dhr']
        d['symbolic_rr'] = tv(sym[i], sym[j])
        d['template'] = float(np.linalg.norm(tmpl[i] - tmpl[j]))
        d['wave_features'] = dw(i, j) if dw else np.nan
        out.append(d)
    return out


def auc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    ok = ~np.isnan(s); s, y = s[ok], y[ok]
    if y.sum() == 0 or (1 - y).sum() == 0:
        return np.nan
    U = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative='two-sided')[0]
    return U / (y.sum() * (1 - y).sum())


def evaluate(D, matched=None):
    res = {}
    for meth in METHODS:
        a = []
        for subj, pairs in D.items():
            P = [p for p in pairs if matched is None or p['dhr'] < matched]
            y = [p['cross'] for p in P]
            if matched is not None and (sum(y) < 3 or len(y) - sum(y) < 3):
                a.append(np.nan); continue
            a.append(auc([p[meth] for p in P], y))
        res[meth] = np.array(a)
    return res


def summary(res, ref='graph_window'):
    lines = []
    for m in METHODS:
        a = res[m]; ok = ~np.isnan(a)
        q1, med, q3 = np.percentile(a[ok], [25, 50, 75]) if ok.any() else (np.nan,) * 3
        if m != ref:
            both = ok & ~np.isnan(res[ref])
            p = stats.wilcoxon(res[ref][both], a[both])[1] if both.sum() >= 5 else np.nan
        else:
            p = np.nan
        lines.append(dict(method=m, n=int(ok.sum()), median=med, q1=q1, q3=q3, mean=float(np.nanmean(a)),
                          p_vs_ref=p))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='results_compare')
    ap.add_argument('--win', type=float, nargs='+', default=[30.0, 60.0])
    ap.add_argument('--match', type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, '00*_ecg.edf')))
    tables = {f: cycle_table(f) for f in files}
    print('cycles per subject:', {os.path.basename(f)[:4]: len(v[0]) for f, v in tables.items()})
    allres = {}
    for W in a.win:
        D = {os.path.basename(f)[:4]: subject_distances(*tables[f], W) for f in files}
        for tag, res in (('all pairs', evaluate(D)), (f'HR-matched (<{a.match:g} bpm)', evaluate(D, a.match))):
            S = summary(res)
            allres[f'{W:g}s {tag}'] = dict(summary=S, per_subject={m: res[m].tolist() for m in METHODS})
            print(f'\n=== window {W:g} s, {tag}')
            for l in S:
                print(f"  {l['method']:18s} n={l['n']:2d}  AUC median {l['median']:.2f} [{l['q1']:.2f}-{l['q3']:.2f}]  "
                      f"mean {l['mean']:.2f}   p vs graph_window {l['p_vs_ref']:.3g}")
            if 'matched' in tag:
                npairs = [sum(1 for p in pr if p['dhr'] < a.match and p['cross']) for pr in D.values()]
                print('  matched cross pairs per subject:', npairs)
    json.dump(allres, open(os.path.join(a.out, 'compare.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
