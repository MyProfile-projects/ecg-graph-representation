"""Additional analyses of the revised paper (all on the 20 tilt-test recordings).

  A. window-pair discrimination of rest vs tilt (AUC per subject) for the graph and
     baseline representations: all pairs, heart-rate-matched pairs, time-gap-matched pairs
  C. amplitude-normalised fixed-window features (is the change only an amplitude change?)
  D. sensitivity of the within-phase null control to the clustering parameters
  E. intermittent changes: a fraction f of tilt cycles mixed into rest windows
  K. k-means instead of the self-organising map on the fixed-window features
  R. reconstruction from the fixed-window states (mean Fourier vector of each state)
  H. heart rate at rest and under tilt (Section 4.1)

    python paper_analyses.py --data DIR_TILT --out results_extra
"""
import argparse, glob, json, os, sys, itertools, time
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_methods as CM
from compare_methods import cycle_table, subject_distances, auc, tv, METHODS
from ecg_graph import cluster, SEED
import build_all as BA

SEEDS = (0, 1, 7, SEED, 123)
CL = dict(n_neurons=30, merge_frac=0.18, min_size=15)


def med_iqr(a):
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    return [float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75)), int(len(a))]


# ------------------------------------------------------------------ A
def gap_matched(pairs, tol=30.0):
    """keep pairs whose time gap lies where both cross- and within-phase pairs exist,
    and every kept cross pair has a within pair with a gap differing by < tol s."""
    c = [p for p in pairs if p['cross']]; w = [p for p in pairs if not p['cross']]
    if not c or not w:
        return []
    wg = np.array([p['gap'] for p in w]); cg = np.array([p['gap'] for p in c])
    keep_c = [p for p in c if np.min(np.abs(wg - p['gap'])) < tol]
    keep_w = [p for p in w if np.min(np.abs(cg - p['gap'])) < tol]
    return keep_c + keep_w


def eval_pairs(D, filt):
    res = {}
    for m in METHODS:
        a = []
        for pairs in D.values():
            P = filt(pairs); y = [p['cross'] for p in P]
            a.append(np.nan if (sum(y) < 3 or len(y) - sum(y) < 3) else auc([p[m] for p in P], y))
        res[m] = np.array(a)
    return res


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1, p[o] * (n - np.arange(n))))
    out = np.empty(n); out[o] = adj; return out


def table_A(res, ref='graph_window'):
    out = {}
    for m in METHODS:
        both = ~np.isnan(res[m]) & ~np.isnan(res[ref])
        p = float(stats.wilcoxon(res[ref][both], res[m][both])[1]) if (m != ref and both.sum() >= 5 and
                                                                     np.any(res[ref][both] != res[m][both])) else None
        out[m] = dict(auc=med_iqr(res[m]), p_vs_graph_window=p)
    ms = [m for m in METHODS if out[m]['p_vs_graph_window'] is not None]
    for m, q in zip(ms, holm([out[m]['p_vs_graph_window'] for m in ms])):
        out[m]['p_holm'] = float(q)
    return out


# ------------------------------------------------------------------ C
def norm_feats(win):
    out = {}
    for k, (X, tw, p1e, p2b) in win.items():
        out[k] = (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12), tw, p1e, p2b)
    return out


def null_summary_cl(feats, seed=SEED, gapped=False, **kw):
    names = sorted(feats); eff, nr, nt, ns = [], [], [], []
    for k in names:
        X, tt, p1e, p2b = feats[k]
        s = BA.segments(tt, p1e, p2b, gapped)
        sel = np.zeros(len(tt), bool)
        for m in s.values():
            sel |= m
        C, lab = cluster(X[sel], seed=seed, **kw); n = len(C); m = {q: v[sel] for q, v in s.items()}
        eff.append(BA.occupancy_shift(lab, m['eR'], m['eT'], n))
        nr.append(BA.occupancy_shift(lab, m['rA'], m['rB'], n)); nt.append(BA.occupancy_shift(lab, m['tA'], m['tB'], n))
        ns.append(n)
    eff, nr, nt = map(np.array, (eff, nr, nt)); null = (nr + nt) / 2
    return dict(effect=[float(eff.mean()), float(eff.std(ddof=1))], null=[float(null.mean()), float(null.std(ddof=1))],
                wins=int((eff > np.maximum(nr, nt)).sum()), n=len(eff), p=float(stats.wilcoxon(eff, null)[1]),
                states=[int(min(ns)), float(np.median(ns)), int(max(ns))], one_state=int(sum(x == 1 for x in ns)))


# ------------------------------------------------------------------ E
def energy(A, B):
    d = lambda P, Q: np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)).mean()
    return 2 * d(A, B) - d(A, A) - d(B, B)


def mixture(tables, FR=(0.05, 0.1, 0.2, 0.3), NW=40, REP=60, seed=SEED):
    """States are learnt from the reference cycles only (first half of rest); the tilt
    cycles are never seen by the clustering, as in prospective monitoring."""
    meth = ('graph_centre_distance', 'graph_novel_fraction', 'nearest_ref', 'outlier_fraction',
            'beat_to_template', 'template_mean', 'template_median', 'energy_distance', 'hr')
    res = {m: {f: [] for f in FR} for m in meth}; nst = []
    D = lambda Q, P: np.sqrt(((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    for rows, p1e, p2b in tables:
        t = np.array([r['t'] for r in rows]); X = np.array([r['win'] for r in rows]); rr = np.array([r['rr'] for r in rows])
        rest = np.where((t > 30) & (t < p1e - 5))[0]; tilt = np.where((t > p2b + 15) & (t < p2b + 275))[0]
        half = len(rest) // 2; ref, pool = rest[:half], rest[half:]
        R = X[ref]
        C, _ = cluster(R, seed=seed, **CL); C = np.asarray(C); nst.append(len(C))
        dc = lambda Q: D(Q, C).min(1); dc_ref = dc(R); dc_med = np.median(dc_ref); dc_thr = np.percentile(dc_ref, 95)
        DR = D(R, R); np.fill_diagonal(DR, np.inf)
        nn_ref = DR.min(1); scale = np.median(nn_ref); thr = np.percentile(nn_ref, 95)
        m_ref, a_ref, hr_ref = np.median(R, 0), R.mean(0), 60 / rr[ref].mean()
        bt = lambda Q: np.sqrt(((Q - m_ref) ** 2).sum(1)); bt_ref = np.median(bt(R))
        def score(idx):
            Q = X[idx]; dn = D(Q, R).min(1); dq = dc(Q)
            return dict(graph_centre_distance=dq.mean() / dc_med, graph_novel_fraction=(dq > dc_thr).mean(),
                        nearest_ref=dn.mean() / scale, outlier_fraction=(dn > thr).mean(),
                        beat_to_template=bt(Q).mean() / bt_ref,
                        template_mean=np.linalg.norm(Q.mean(0) - a_ref),
                        template_median=np.linalg.norm(np.median(Q, 0) - m_ref),
                        energy_distance=energy(Q, R), hr=abs(60 / rr[idx].mean() - hr_ref))
        rs = np.random.RandomState(1)
        base = [score(rs.choice(pool, NW, replace=False)) for _ in range(REP)]
        for f in FR:
            k = int(round(f * NW))
            mix = [score(np.r_[rs.choice(pool, NW - k, replace=False), rs.choice(tilt, k, replace=False)])
                   for _ in range(REP)]
            for m in meth:
                res[m][f].append(auc([s_[m] for s_ in base] + [s_[m] for s_ in mix], [0] * REP + [1] * REP))
    return {m: {str(f): med_iqr(v) for f, v in d.items()} for m, d in res.items()}, \
           {m: {str(f): list(map(float, v)) for f, v in d.items()} for m, d in res.items()}, nst


def null_kmeans(feats, K=None, seed=SEED):
    """Within-phase null control with k-means; K = number of SOM states of the subject if None."""
    from sklearn.cluster import KMeans
    names = sorted(feats); eff, nr, nt = [], [], []
    for k in names:
        X, tt, p1e, p2b = feats[k]; s = BA.segments(tt, p1e, p2b)
        sel = np.zeros(len(tt), bool)
        for m in s.values():
            sel |= m
        Z = X[sel]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
        n = K or len(cluster(X[sel], seed=seed, **CL)[0])
        lab = KMeans(n_clusters=n, n_init=10, random_state=seed).fit_predict(Z) if n > 1 else np.zeros(len(Z), int)
        m = {q: v[sel] for q, v in s.items()}
        eff.append(BA.occupancy_shift(lab, m['eR'], m['eT'], n))
        nr.append(BA.occupancy_shift(lab, m['rA'], m['rB'], n)); nt.append(BA.occupancy_shift(lab, m['tA'], m['tB'], n))
    eff, nr, nt = map(np.array, (eff, nr, nt)); null = (nr + nt) / 2
    return dict(effect=[float(eff.mean()), float(eff.std(ddof=1))], null=[float(null.mean()), float(null.std(ddof=1))],
                wins=int((eff > np.maximum(nr, nt)).sum()), n=len(eff), p=float(stats.wilcoxon(eff, null)[1]))


def recon_window_states(files, seed=SEED, n_harm=20):
    """Vertices of the fixed-window graph made invertible: each state is represented by the mean
    Fourier vector (n_harm harmonics) of its cycles; error of reconstructing every cycle from it."""
    import ecg_graph as eg
    out = []
    for f in files:
        sig, fs, _ = eg.read_with_marks(f); bad, hf = eg.bad_mask(sig, fs); r, _ = eg.detect_r(sig, fs)
        a, b, st = int(0.25 * fs), int(0.45 * fs), int(0.02 * fs)
        W, V, segs = [], [], []
        for i in range(len(r) - 1):
            i0, i1 = r[i], r[i + 1]; d = (i1 - i0) / fs
            if d < 0.3 or d > 2.0 or bad[i0:i1].any() or i0 - a < 0 or i0 + b >= len(hf) or bad[i0 - a:i0 + b].any():
                continue
            w = hf[i0 - a:i0 + b]; W.append(w[::st] - w[:int(0.05 * fs)].mean())
            T, a0, ak, bk = eg.fourier_vec(hf[i0:i1], fs, n_harm); V.append(np.concatenate(([T, a0], ak, bk)))
            segs.append(hf[i0:i1])
        W, V = np.array(W), np.array(V)
        C, lab = cluster(W, seed=seed, **CL); K = len(C)
        Cf = np.array([V[lab == c].mean(0) for c in range(K)])
        e = [eg.reconstruction_error(segs[k], eg.vec_to_cycle(Cf[lab[k]], fs)) for k in range(0, len(V), 5)]
        n_samp = sum(len(x) for x in segs); n_graph = K * (2 * n_harm + 2) + K * K
        out.append(dict(name=os.path.basename(f)[:4], states=K, err=float(np.median(e)), compression=n_samp / n_graph))
    e = np.array([o['err'] for o in out]); c = np.array([o['compression'] for o in out])
    return dict(per_recording=out, err=[float(e.mean()), float(e.std(ddof=1))], compression=float(np.median(c)),
                states=[int(min(o['states'] for o in out)), int(max(o['states'] for o in out))])


def heart_rate(tables):
    h0, h1 = [], []
    for rows, p1e, p2b in tables:
        t = np.array([r['t'] for r in rows]); rr = np.array([r['rr'] for r in rows]); nn = np.array([r['nn'] for r in rows])
        h0.append(60 / np.median(rr[(t > 30) & (t < p1e - 5) & nn])); h1.append(60 / np.median(rr[(t > p2b + 15) & (t < p2b + 275) & nn]))
    h0, h1 = np.array(h0), np.array(h1)
    return dict(rest_min=float(h0.min()), rest_max=float(h0.max()), rest_median=float(np.median(h0)),
                increase=int((h1 > h0).sum()), n=len(h0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='results_extra'); ap.add_argument('--only', default='ABCDE')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, '00*_ecg.edf'))); names = [os.path.basename(f)[:4] for f in files]
    T0 = time.time(); R = {}
    tables = [cycle_table(f) for f in files]
    print(f'cycle tables: {sum(len(t[0]) for t in tables)} cycles, {time.time()-T0:.0f} s', flush=True)
    if 'A' in a.only:
        R['A'] = {}
        for W in (30.0, 60.0):
            D = {nm: subject_distances(*tb, W) for nm, tb in zip(names, tables)}
            for tag, filt in (('all', lambda P: P), ('hr_matched', lambda P: [p for p in P if p['dhr'] < 3.0]),
                              ('gap_matched', gap_matched)):
                res = eval_pairs(D, filt); R['A'][f'{W:g}s_{tag}'] = table_A(res)
                R['A'][f'{W:g}s_{tag}_per_subject'] = {m: list(map(float, res[m])) for m in METHODS}
                print(f'\nA. {W:g} s windows, {tag}:', flush=True)
                for m in METHODS:
                    q = R['A'][f'{W:g}s_{tag}'][m]
                    print(f"   {m:18s} AUC {q['auc'][0]:.2f} [{q['auc'][1]:.2f}-{q['auc'][2]:.2f}] n={q['auc'][3]}"
                          f"  p={q['p_vs_graph_window']}")
    if any(c in a.only for c in 'CDK'):
        win = {}
        for f in files:
            X, tw = BA.window_features(f)
            _, _, p1e, p2b = BA.vectors_with_time(f, ch=BA.CH_TILT, n_harm=6)
            win[os.path.basename(f)[:4]] = (X, tw, p1e, p2b)
    if 'C' in a.only:
        R['C'] = {}
        for tag, F in (('window', win), ('window_normalised', norm_feats(win))):
            for gp in (False, True):
                k = tag + ('_gapped' if gp else '')
                rs = [null_summary_cl(F, seed=sd, gapped=gp, **CL) for sd in SEEDS]
                R['C'][k] = dict(main=rs[SEEDS.index(SEED)], seeds=rs)
                r = rs[SEEDS.index(SEED)]
                print(f"\nC. {k:28s} effect {r['effect'][0]:.2f}±{r['effect'][1]:.2f} null {r['null'][0]:.2f}±{r['null'][1]:.2f} "
                      f"{r['wins']}/20 p={r['p']:.1e} states {r['states']} | seeds wins {[x['wins'] for x in rs]}", flush=True)
    if 'D' in a.only:
        R['D'] = []
        grid = [(n_, rs_, mf, 15) for n_, rs_, mf in itertools.product((20, 30, 40), (0.2, 0.3, 0.45), (0.12, 0.18, 0.24))]
        grid += [(30, rs_, 0.18, 15) for rs_ in (0.1, 0.15, 0.25, 0.35, 0.4)]
        grid += [(30, 0.3, 0.18, ms) for ms in (10, 25)]
        for nn_, rs_, mf, ms in grid:
            r = null_summary_cl(win, seed=SEED, n_neurons=nn_, merge_frac=mf, min_size=ms, r_start=rs_)
            r.update(n_neurons=nn_, r_start=rs_, merge_frac=mf, min_size=ms); R['D'].append(r)
            print(f"D. N={nn_} r_start={rs_} merge={mf} min={ms}: effect {r['effect'][0]:.2f} null {r['null'][0]:.2f} "
                  f"{r['wins']}/20 p={r['p']:.1e} states {r['states']} one-state {r['one_state']}", flush=True)
    if 'E' in a.only:
        R['E'] = {}
        for sd in SEEDS:
            s, per, nst = mixture(tables, seed=sd); R['E'][str(sd)] = dict(summary=s, per_subject=per, states=nst)
            print(f'\nE. seed {sd}: states {nst}')
            for m, d in s.items():
                print(f'   {m:18s}', '  '.join(f"{f}: {v[0]:.2f} [{v[1]:.2f}-{v[2]:.2f}]" for f, v in d.items()), flush=True)
    if 'K' in a.only:
        R['K'] = {'K_as_SOM': null_kmeans(win)}
        for K in (2, 3, 4):
            R['K'][f'K={K}'] = null_kmeans(win, K=K)
        for k, r in R['K'].items():
            print(f"K. k-means {k:10s}: effect {r['effect'][0]:.2f} null {r['null'][0]:.2f} {r['wins']}/20 p={r['p']:.1e}", flush=True)
    if 'R' in a.only:
        R['R'] = recon_window_states(files)
        print(f"R. reconstruction from fixed-window states: error {R['R']['err'][0]:.1f} ± {R['R']['err'][1]:.1f} %, "
              f"compression {R['R']['compression']:.0f}x, states {R['R']['states']}", flush=True)
    if 'H' in a.only:
        R['H'] = heart_rate(tables); print('H. heart rate:', R['H'], flush=True)
    json.dump(R, open(os.path.join(a.out, f'extra_{a.only}.json'), 'w'), indent=1, default=float)
    print(f'done in {time.time()-T0:.0f} s')


if __name__ == '__main__':
    main()
