"""One command for the whole paper: every number, table and figure.

    python run_all.py --data DIR_TILT [--roh DIR_ROHMINE] [--mitdb DIR_MITDB] [--out results]

Steps
  1. build_all.py        annotation, Tables 1-2, null control (Fourier and fixed window),
                         reconstruction, Supplementary Table S2, base figures
  2. paper_analyses.py   benchmark of window pairs (Table 4), amplitude normalisation and
                         time-gap matching (Table 3), k-means, parameter grid, reconstruction
                         from the fixed-window states, intermittent changes (Table 5);
                         wtsee_check.py: agreement with a second R-peak detector
  3. figures_revised.py  Figures 3-5 of the paper (fixed-window state graph)
  4. mitdb_check.py      R-peak detection on the MIT-BIH Arrhythmia Database (only with --mitdb)
  5. the figures are collected under their numbers in the paper: <out>/paper_figures/Figure1-5, S1-S2

--data   the 20 tilt-test recordings 0011_ecg.edf ... 0030_ecg.edf
--roh    optional: ROHMINE test-database recordings (07_..., 10_..., 01_..., 03_...); needed for Fig. 7
--mitdb  optional: folder with the MIT-BIH files 100.dat/.hea/.atr ... 234 (from PhysioNet)
--fast   skip the five-seed robustness runs of step 1
"""
import argparse, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(args):
    print('\n>>> ' + ' '.join(os.path.basename(a) if a.endswith('.py') else a for a in args), flush=True)
    subprocess.run([sys.executable] + args, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--roh')
    ap.add_argument('--mitdb')
    ap.add_argument('--out', default='results')
    ap.add_argument('--fast', action='store_true')
    a = ap.parse_args()
    os.environ.setdefault('FIG_FONT', 'sans')       # figures in a sans-serif font, PNG at 600 dpi (journal requirements)
    os.environ.setdefault('FIG_PNG_DPI', '600')
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); t0 = time.time()
    data = os.path.abspath(a.data)

    cmd = [os.path.join(HERE, 'build_all.py'), '--data', data, '--out', os.path.join(out, 'base')]
    if a.roh:
        cmd += ['--roh', os.path.abspath(a.roh)]
    if a.fast:
        cmd += ['--fast']
    run(cmd)
    extra = os.path.join(out, 'extra')
    for part in ('AH', 'CK', 'DR', 'E'):
        run([os.path.join(HERE, 'paper_analyses.py'), '--data', data, '--out', extra, '--only', part])
    with open(os.path.join(out, 'wtsee_check.txt'), 'w') as fh:     # second R-peak detector (Section 3.1)
        subprocess.run([sys.executable, os.path.join(HERE, 'wtsee_check.py'), '--data', data], check=True,
                       stdout=fh, cwd=out)
    run([os.path.join(HERE, 'figures_revised.py'), '--data', data, '--extra', extra, '--out', os.path.join(out, 'revised')])
    if a.mitdb:
        run([os.path.join(HERE, 'mitdb_check.py'), '--data', os.path.abspath(a.mitdb),
             '--out', os.path.join(out, 'mitdb_results.csv')])

    base, rev = os.path.join(out, 'base', 'figures'), os.path.join(out, 'revised', 'figures')
    figs = {'Figure1_phase_scheme': (base, 'fig2'), 'Figure2_within_phase_control': (rev, 'fig3'),
            'Figure3_benchmark': (rev, 'fig6'), 'Figure4_intermittent': (rev, 'fig7'),
            'Figure5_forward_inverse': (base, 'fig4'), 'FigureS1_annotation': (base, 'fig1'),
            'FigureS2_transformation_cycle': (base, 'fig5')}
    dst = os.path.join(out, 'paper_figures'); os.makedirs(dst, exist_ok=True)
    for name, (d, f) in figs.items():
        for ext in ('pdf', 'png'):
            src = os.path.join(d, f'{f}.{ext}')
            if os.path.exists(src):
                shutil.copy(src, os.path.join(dst, f'{name}.{ext}'))
    print(f'\nDone in {time.time() - t0:.0f} s. Results: {out}')
    print('  base/numbers.txt          numbers of Tables 1-3 and Sections 3.1-3.3, 3.6-3.7')
    print('  extra/*.json              Tables 3-5, k-means, parameter grid, reconstruction, heart rate')
    print('  wtsee_check.txt           agreement with the second R-peak detector')
    print('  revised/revised_numbers.json  states and stability of the fixed-window graph')
    print('  paper_figures/            Figures 1-5 and S1-S2 under their numbers in the paper')


if __name__ == '__main__':
    main()
