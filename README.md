<p align="center">
  <img src="assets/banner.png" alt="ECG to graph of cardiac cycle states (schematic)" width="100%">
</p>

<h1 align="center">Beyond heart rate</h1>
<p align="center"><b>a cardiac cycle state graph for tracking ECG waveform changes missed by rhythm analysis</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/data-20%20EDF%2B%20recordings-2e7d32" alt="20 EDF+ recordings">
  <img src="https://img.shields.io/badge/cardiac%20cycles-13%20918-c62828" alt="13 918 cardiac cycles">
  <img src="https://img.shields.io/badge/paper-under%20review-f9a825" alt="Paper under review">
  <img src="https://img.shields.io/badge/MIT--BIH-Se%2099.39%25%20%2F%20PPV%2099.66%25-6a1b9a" alt="MIT-BIH validation">
  <img src="https://img.shields.io/badge/reproducible-one%20command-1565c0" alt="One-command build">
</p>

<p align="center">
  <b>English</b> · <a href="README_RU.md">Русский</a>
</p>

---

## What this is

A long-term ECG is turned into a **weighted directed graph**. Each cardiac cycle is described by its
waveform in a fixed window around the R peak (−250…+450 ms, independent of the RR interval); the cycles
are clustered by a self-organising map; the clusters become the **vertices** (typical cycle waveforms)
and the transition frequencies between consecutive cycles the **edges**. A partial Fourier expansion
of each cycle keeps the vertices compact and invertible: traversing the graph synthesises a plausible ECG.

<p align="center">
  <img src="paper-2026/results/paper_figures/Figure5_forward_inverse.png" alt="Forward and inverse transforms" width="85%">
</p>

## Key results

20 passive head-up tilt recordings (rest → 45° tilt), lead II, 500 Hz.

| Analysis | Result |
|---|---|
| R-peak detection, MIT-BIH Arrhythmia Database (48 records, AAMI ±150 ms) | Se 99.39 %, PPV 99.66 % |
| State occupancy shift across the tilt vs within-phase control | effect > control in 16–19 / 20 subjects over five initialisations (default: 0.70 ± 0.28 vs 0.10 ± 0.09, p = 1.9 × 10⁻⁶) |
| Same with time-gap matching / amplitude normalisation | 18 / 20 and 17 / 20 subjects |
| k-means instead of the self-organising map | 17–20 / 20 subjects (2–4 clusters) |
| Rest vs tilt, heart-rate-matched 30-s windows (median AUC) | graph 0.99, median template 1.00, heart rate 0.51, HRV 0.60, symbolic dynamics 0.64 |
| Intermittent change: 5 % of tilt cycles in a window (AUC) | graph learnt from a reference period 0.94–0.96; per-beat template 0.91; averaged templates ≤ 0.53 |
| Reconstruction | cycle from its Fourier vector 2.2 ± 0.6 %; from the mean Fourier vector of its state 8.8 ± 1.2 %; graph ≈ 2900 times smaller than the signal |

<p align="center">
  <img src="paper-2026/results/paper_figures/Figure3_benchmark.png" alt="Benchmark" width="95%">
</p>

## Quick start

```bash
git clone https://github.com/MyProfile-projects/ecg-graph-representation.git
cd ecg-graph-representation
pip install -r paper-2026/requirements.txt

# every number, table and figure of the paper (about 8 min)
python paper-2026/code/run_all.py --data . --out my_results \
       --roh PATH_TO_ROHMINE_RECORDINGS --mitdb PATH_TO_MITBIH
```

* `--data .` — the 20 tilt-test recordings `0011_ecg.edf … 0030_ecg.edf` in the repository root.
* `--roh` — optional: ROHMINE test-database recordings (see *Data*); needed only for Supplementary Figure S2.
* `--mitdb` — optional: the MIT-BIH Arrhythmia Database files (`100.dat/.hea/.atr` …) from
  [PhysioNet](https://physionet.org/content/mitdb/1.0.0/); needed only for the detector validation.
* `--fast` skips the five-seed robustness runs of the first step.
* Independent check of the R-peak detection with a second detector (wavelet + Shannon energy):
  `python paper-2026/code/wtsee_check.py --data .`

## Repository layout

```
ecg-graph-representation/
├── 0011_ecg.edf … 0030_ecg.edf      20 anonymised tilt-test recordings (EDF+, 3 leads, 500 Hz)
├── paper-2026/                       ← the current version of the paper
│   ├── code/
│   │   ├── run_all.py                one command: runs everything below in order
│   │   ├── build_all.py              annotation, Tables 1–2, null control, reconstruction
│   │   ├── paper_analyses.py         benchmark, controls, k-means, parameter grid,
│   │   │                             reconstruction, intermittent changes (Tables 2–3, S4–S8)
│   │   ├── figures_revised.py        Figures 2–4 (fixed-window state graph)
│   │   ├── compare_methods.py        representations and distances used by the benchmark
│   │   ├── mitdb_check.py            R-peak detection on MIT-BIH
│   │   ├── ecg_graph.py              core methods: detection, Fourier vectors, SOM, graphs
│   │   ├── figures.py                figures at true print size
│   │   └── wtsee.py, wtsee_check.py  second R-peak detector and the comparison
│   ├── results/
│   │   ├── paper_figures/            Figures 1–5 and S1–S2 under their numbers in the paper (PDF, PNG)
│   │   ├── base/                     numbers.txt, Tables 1, S1 and S3 (CSV, LaTeX)
│   │   ├── extra/                    Tables 2–3 and S4–S8 (JSON)
│   │   ├── wtsee_check.txt           agreement with the second R-peak detector
│   │   ├── revised/                  states and stability of the fixed-window graph
│   │   ├── mitdb_results.csv         per-record detection (Supplementary Table S2)
│   │   └── run_log.txt               full console output of run_all.py
│   ├── supplementary/                Supplementary material
│   └── requirements.txt
└── *.ipynb, *.py, series.pkl         earlier version of the analysis (see below)
```

## Data

* **Tilt test** — 20 anonymised recordings in the repository root: 5 min supine rest, then a 45° tilt
  for 5 min; leads I, II, III at 500 Hz; test phases are marked by EDF+ annotations. The study
  protocol was approved by the Ethics Committee of the National Medical Research Center for Therapy
  and Preventive Medicine (Protocol No. 02-01/24, 12 March 2024); all subjects signed consent forms.
* **MIT-BIH Arrhythmia Database** — available from PhysioNet; not redistributed here.
* **Test database** — recordings of the test database of the Russian Society of Holter Monitoring and
  Noninvasive Electrophysiology (ROHMINE), distributed by the society at
  [rohmine.org](https://rohmine.org); they are not redistributed here.

## Changes in this version

* R-peak threshold lowered from 0.35 to 0.15 of the local QRS level: large ectopic beats no longer
  hide neighbouring normal beats (MIT-BIH sensitivity 96.0 % → 99.4 %).
* States are defined by the RR-independent fixed-window waveform; the Fourier vector is kept for
  compact storage and reconstruction.
* Added: benchmark against rhythm- and waveform-based measures, heart-rate- and time-gap-matched
  comparisons, amplitude normalisation, k-means, parameter grid (including the neighbourhood radius),
  intermittent-change test with states learnt from a reference period, MIT-BIH validation; RMSSD/pNN50 in the benchmark use only adjacent accepted intervals.

## Earlier version

The notebooks and scripts in the repository root (`article_code.ipynb`, `article_code_ENG.ipynb`,
`ecg_graph_full.py` and others) belong to an **earlier version of the analysis** and are kept for
reference; their numbers differ from the current paper. **Use `paper-2026/` to reproduce the paper.**

## Citation

The paper is under review; the reference will be added here after publication.
