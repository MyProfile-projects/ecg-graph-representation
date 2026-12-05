"""Figures and numbers of the revised paper that are based on the fixed-window state graph.

    python figures_revised.py --data DIR_TILT --extra results_extra --out results_revised

Reads extra_A*.json and extra_E.json written by paper_analyses.py and produces
  fig3  occupancy shift vs within-phase null + state stability (fixed-window graph)
  fig6  rest/tilt discrimination of window pairs: graph vs baseline representations
  fig7  intermittent changes: AUC against the fraction of tilt cycles in a window
  revised_numbers.json
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figures as F
from figures import _fig, save, ACC, BLUE, DARK
import build_all as BA
from ecg_graph import cluster, build_graph, SEED
from paper_analyses import null_summary_cl, CL, SEEDS
F.WIDTH_CM.update(fig6=16, fig7=13)

LABEL = {'graph_window': 'State graph (fixed window)', 'graph': 'State graph (Fourier)',
         'graph_noT': 'State graph (Fourier, no T)', 'graph_transitions': 'Graph transitions (Fourier)',
         'template': 'Median template', 'wave_features': 'Wave amplitudes/intervals',
         'hr_only': 'Heart rate', 'hrv': 'HRV (HR, SDNN, RMSSD, pNN50)', 'symbolic_rr': 'Symbolic dynamics (RR)',
         'graph_centre_distance': 'Graph: distance to state centres', 'graph_novel_fraction': 'Graph: share of cycles far from all states',
         'beat_to_template': 'Per-beat distance to median template', 'nearest_ref': 'Nearest reference cycle',
         'outlier_fraction': 'Outlier fraction', 'template_mean': 'Mean template', 'template_median': 'Median template',
         'energy_distance': 'Energy distance', 'hr': 'Heart rate'}


def full_phase(win, seed):
    out = dict(n=[], D=[], s_rest=[], s_tilt=[], names=sorted(win))
    for k in out['names']:
        X, tt, p1e, p2b = win[k]
        m1 = (tt > 30) & (tt < p1e - 5); m2 = (tt > p2b + 15) & (tt < p2b + 275); sel = m1 | m2
        C, lab = cluster(X[sel], seed=seed, **CL); n = len(C); t = tt[sel]; in1 = (t > 30) & (t < p1e - 5)
        out['n'].append(n); out['D'].append(BA.occupancy_shift(lab, in1, ~in1, n))
        for mask, key in ((in1, 's_rest'), (~in1, 's_tilt')):
            L = lab[mask]; M, P = build_graph(L, n); w = np.array([(L == c).mean() for c in range(n)])
            out[key].append(float(sum(w[i] * P[i, i] for i in range(n))))
    return out


def null_per_subject(win, seed=SEED):
    names = sorted(win); eff, nmax = [], []
    for k in names:
        X, tt, p1e, p2b = win[k]; s = BA.segments(tt, p1e, p2b)
        sel = np.zeros(len(tt), bool)
        for m in s.values():
            sel |= m
        C, lab = cluster(X[sel], seed=seed, **CL); n = len(C); m = {q: v[sel] for q, v in s.items()}
        eff.append(BA.occupancy_shift(lab, m['eR'], m['eT'], n))
        nmax.append(max(BA.occupancy_shift(lab, m['rA'], m['rB'], n), BA.occupancy_shift(lab, m['tA'], m['tB'], n)))
    return names, np.array(eff), np.array(nmax)


def fig3(names, eff, nul, out):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig = _fig('fig3', 6.0, layout='constrained'); ax = fig.subplots(1, 1)
    order = np.argsort(eff); win = eff > nul
    ax.barh(range(len(eff)), eff[order], height=0.7, color=[ACC if win[i] else '#bbb' for i in order])
    ax.scatter(nul[order], range(len(eff)), marker='|', s=40, color='k', zorder=5, linewidths=0.9)
    ax.set_yticks(range(len(eff))); ax.set_yticklabels([names[k] for k in order], fontsize=6.5)
    ax.set_xlabel('State occupancy shift D (fixed-window state graph)'); ax.set_xlim(0, 1)
    ax.set_title(f'Shift across the tilt exceeds both within-phase values in {int(win.sum())} of {len(eff)} subjects', pad=3)
    ax.legend(handles=[Patch(color=ACC, label='rest B vs tilt A: exceeds control'), Patch(color='#bbb', label='does not exceed'),
                       Line2D([], [], color='k', marker='|', ls='none', ms=7, label='within-phase control (larger of two)')],
              loc='lower right', fontsize=6.5, handlelength=1.2, borderpad=0.3)
    ax.grid(alpha=.25, axis='x'); save(fig, out, 'fig3')


def fig6(A, out, W='30'):
    meths = ['graph_window', 'template', 'wave_features', 'graph', 'graph_transitions', 'hr_only', 'hrv', 'symbolic_rr']
    fig = _fig('fig6', 6.2, layout='constrained'); axs = fig.subplots(1, 3, sharey=True)
    for ax, (tag, title) in zip(axs, (('all', 'All pairs'), ('hr_matched', 'HR-matched, |ΔHR| < 3 bpm'),
                                      ('gap_matched', 'Time-gap-matched'))):
        per = A[f'{W}s_{tag}_per_subject']
        for i, m in enumerate(meths):
            v = np.array(per[m], float); v = v[~np.isnan(v)]
            y = len(meths) - 1 - i
            ax.scatter(v, y + np.random.RandomState(i).uniform(-0.18, 0.18, len(v)), s=4, color='#999', lw=0, zorder=2)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color=ACC if m.startswith('graph') else BLUE, lw=1, zorder=3)
            ax.plot(md, y, 'o', color=ACC if m.startswith('graph') else BLUE, ms=3.5, zorder=4)
        ax.axvline(0.5, color='k', lw=0.5, ls=':'); ax.set_xlim(0.2, 1.02); ax.grid(alpha=.25, axis='x')
        ax.set_title(title + f' (n = {len(v)})', pad=3, fontsize=7); ax.set_xlabel('AUC per subject')
    axs[0].set_yticks(range(len(meths))); axs[0].set_yticklabels([LABEL[m] for m in meths[::-1]], fontsize=7)
    save(fig, out, 'fig6')


def fig7(E, out):
    meths = ['graph_centre_distance', 'graph_novel_fraction', 'nearest_ref', 'outlier_fraction', 'beat_to_template',
             'template_mean', 'template_median', 'energy_distance', 'hr']
    sty = {'graph_centre_distance': (ACC, '-', 'o'), 'graph_novel_fraction': (ACC, '--', 's'), 'nearest_ref': (DARK, '-', '^'),
           'beat_to_template': ('#2a9d8f', '-', 'P'),
           'outlier_fraction': (DARK, '--', 'v'), 'template_mean': (BLUE, '-', 'D'), 'template_median': (BLUE, '--', 'd'),
           'energy_distance': ('#777', '-', 'x'), 'hr': ('#777', ':', '+')}
    fig = _fig('fig7', 6.5, layout='constrained'); ax = fig.subplots(1, 1)
    main = E[str(SEED)]['summary']; fr = [float(f) for f in main['graph_centre_distance']]
    for m in meths:
        c, ls, mk = sty[m]; md = [main[m][f][0] for f in main[m]]
        ax.plot(np.array(fr) * 100, md, ls=ls, marker=mk, color=c, label=LABEL[m], ms=3.5)
        if m.startswith('graph'):
            lo = [min(E[s]['summary'][m][f][0] for s in E) for f in main[m]]
            hi = [max(E[s]['summary'][m][f][0] for s in E) for f in main[m]]
            ax.fill_between(np.array(fr) * 100, lo, hi, color=c, alpha=.12, lw=0)
    ax.axhline(0.5, color='k', lw=0.5, ls=':'); ax.set_xlabel('Share of tilt cycles in a 40-cycle rest window (%)')
    LEG_OUT = os.environ.get('FIG_FONT', '') == 'sans'
    ax.set_ylabel('AUC (median over 20 subjects)'); ax.set_ylim(0.4, 1.02); ax.grid(alpha=.25)
    if LEG_OUT:   # legend under the axes, so that it hides no line
        ax.legend(fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False)
    else:
        ax.legend(fontsize=6.5, ncol=2, loc='lower right')
    save(fig, out, 'fig7')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True)
    ap.add_argument('--extra', required=True); ap.add_argument('--out', default='results_revised')
    a = ap.parse_args(); FIG = os.path.join(a.out, 'figures'); os.makedirs(FIG, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, '00*_ecg.edf'))); win = {}
    for f in files:
        X, tw = BA.window_features(f); _, _, p1e, p2b = BA.vectors_with_time(f, ch=BA.CH_TILT, n_harm=6)
        win[os.path.basename(f)[:4]] = (X, tw, p1e, p2b)
    N = {}
    fp = {sd: full_phase(win, sd) for sd in SEEDS}
    for sd, r in fp.items():
        p = stats.wilcoxon(r['s_rest'], r['s_tilt'])[1]
        N[f'full_phase_seed{sd}'] = dict(states=[int(min(r['n'])), float(np.median(r['n'])), int(max(r['n']))],
                                         one_state=int(sum(x == 1 for x in r['n'])),
                                         D=[float(np.mean(r['D'])), float(np.std(r['D'], ddof=1))],
                                         stability=[float(np.mean(r['s_rest'])), float(np.mean(r['s_tilt'])), float(p),
                                                    int((np.array(r['s_tilt']) > np.array(r['s_rest'])).sum())])
        print(sd, N[f'full_phase_seed{sd}'])
    names, eff, nmax = null_per_subject(win)
    fig3(names, eff, nmax, FIG)
    N['null_window_per_subject'] = dict(names=names, effect=eff.tolist(), null_max=nmax.tolist())
    A = json.load(open(sorted(glob.glob(os.path.join(a.extra, 'extra_A*.json')))[0]))['A']
    E = json.load(open(os.path.join(a.extra, 'extra_E.json')))['E']
    fig6(A, FIG); fig7(E, FIG)
    json.dump(N, open(os.path.join(a.out, 'revised_numbers.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
