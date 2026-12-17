# Spending Expert Votes Wisely: Simulated Active Learning for Labeling IIIC EEG Patterns

EPFL CS-433 Machine Learning, Project 2 (ML4Science), December 2026.

Models that detect seizures and other harmful EEG patterns need many expert labels ("votes"), and experts often disagree. We ask how a limited number of votes is best spent: on new segments, or on more votes for segments that already have some? We simulate active learning on the HMS dataset by revealing its real expert votes step by step, and compare selection strategies with two models, logistic regression on spline features (spline LR) and XGBoost.

**Authors:** Davíð Júlían Jónsson, Nicolas Fontaine, Nathan Amir Azimov
**Supervisor:** Dr. Una Pale Simon, Neurointensive Care Unit, University Hospital Zurich
**Report:** submitted separately; figure and table numbers below refer to it.

## Main results

Spline LR, test set, 10 seeds. 100% is the same model trained on all 73,587 votes.

- **Small budget:** two votes per new segment, chosen by uncertainty, reach 90% with 4% of all votes (2,916).
- **Larger budget:** only strategies that may ask for more votes on labeled segments reach 95% in all seeds.
- **Weighting matters:** weighting each segment by its number of votes cuts the votes uncertainty sampling needs for 95% from 22,426 to 9,475.

## Quick start

Tested with Python 3.13.11 on macOS (Apple M3 Pro, 11 cores, 18 GB RAM). Exact package versions matter for getting identical numbers.

```bash
git clone https://github.com/daviijulian/ml-project-2.git
cd ml-project-2
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Make Jupyter use this environment, even if you have your own "python3" kernel
export JUPYTER_PREFER_ENV_PATH=1  # Windows: set JUPYTER_PREFER_ENV_PATH=1

# All figures and tables of the report, from the saved runs (under a minute)
jupyter nbconvert --to notebook --execute --inplace notebooks/ALfinal.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/report_figures.ipynb

# The simulation itself: replays the start of one run and compares it with the saved results (5 s)
python scripts/check_one_run.py
```

`report_figures.ipynb` writes the figures to `results/figures/` and `report/figures/`. Its last cell prints every number cited in the report and ends with "All checks passed."

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

## Data

The prepared tables are in [`data/`](data/README.md): 17,089 EEG segments with 94 features, the expert votes, and the split. They are derived from the [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) dataset (CC BY-NC 4.0) and were prepared by Dr. Una Pale Simon. [data/README.md](data/README.md) describes the files, the changes to the original data and the license. The raw EEG is not included and not needed.

The split is by patient (column `group` in `data/train_test.csv`):

| Group | Segments | Votes per segment | Use |
|---|---|---|---|
| `train_pool` | 5,569 | at least 5 | training pool |
| `test` | 1,155 | at least 10 | test set |
| `excluded_low_votes` | 7,908 | 1–4 | only in the low-vote experiment |
| `excluded_test_patient` | 2,457 | under 10 | never used |

## Repository structure

```
├── README.md
├── requirements.txt
├── data/                      prepared tables, with their own README
├── src/                       shared code
│   ├── __init__.py            loads the data
│   ├── preprocessing.py       imputation, Yeo-Johnson, scaling, feature selection
│   ├── models.py              spline LR, XGBoost and random forest on soft labels
│   ├── active_learning.py     hidden votes, selection strategies, simulation loop
│   ├── evaluation.py          KL, macro-F1, cross-validation folds, performance scale, area
│   └── plotting.py            colors and helpers for the learning curves
├── scripts/                   long runs; each writes its results to results/
│   ├── select_features.py     selects the 30 features
│   ├── al_final.py            final runs on the test set
│   ├── final_segment_scores.py  test KL per segment, for the confidence intervals
│   ├── check_one_run.py       replays one run and compares it with the saved results
│   ├── al_runs.py, al_stall.py, al_v4.py            development runs (ALv2, ALv3, ALv4)
│   └── start_check.py, weighting_check.py           small checks for ALv4
├── notebooks/
│   ├── report_figures.ipynb   all figures, Tables I, II, IV and V, and every cited number
│   ├── ALfinal.ipynb          analysis of the final runs
│   ├── models/                feature selection, tuning and comparison of the models
│   └── development/           experiments on the practice split (Table III)
├── results/                   saved runs, selected_features.json, figures/
├── report/figures/            the figures as used in the report
└── archive/                   files that nothing reads any more
```

## Reproducing the results

Run everything from the project folder. **All results are already in `results/`, so every step before 5 can be skipped.** Times are for the machine above.

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Feature selection | `python scripts/select_features.py` (checks; `--save` overwrites) | `results/selected_features.json` | 5 s |
| 2a. Feature count, spline LR tuning (24 combinations) | run `notebooks/models/Data_preparation_and_LogisticRegression.ipynb` | in the notebook | 2 min |
| 2b. XGBoost tuning (40 random combinations) | run `notebooks/models/XGBoost.ipynb` | in the notebook | 10 min |
| 3a. Final runs, spline LR (90 runs) | `python scripts/al_final.py spline_lr` | `results/al_final_spline_lr*.csv`, `*_segments.npz` | about 30 min |
| 3b. Final runs, XGBoost (60 runs) | `python scripts/al_final.py xgboost` | `results/al_final_xgboost*.csv`, `*_segments.npz` | about 55 min |
| 4. Test KL per segment | `python scripts/final_segment_scores.py spline_lr`, then `xgboost` | `results/al_final_*_segment_kl.npz` | 11 min for spline LR |
| 5. Figures and tables | run `notebooks/ALfinal.ipynb`, then `notebooks/report_figures.ipynb` | `results/al_final_*_table.csv`, `results/figures/`, `report/figures/` | 15 s |

- `al_final.py` never overwrites results: move `results/al_final_<model>*` away before rerunning step 3.
- Notebooks run in Jupyter or with `jupyter nbconvert --to notebook --execute --inplace <notebook>`.
- If a check in a notebook fails, first make sure its kernel is the environment from the quick start: `import sys; print(sys.executable)` should point to `.venv`. Other scikit-learn versions give slightly different models (we saw this with 1.8).
- Preprocessing is fitted on the training pool only. The chosen hyperparameters are the defaults in `src/models.py`.
- **Cross-validation:** 5 folds, grouped by patient and stratified by majority class (`get_cv_folds` in `src/evaluation.py`).

**Random seeds:** 42 for the cross-validation folds, feature selection and hyperparameter search. Seeds 0–9 for the active learning runs; a seed sets the starting segments, the order of the votes, the random picks and XGBoost's own randomness, so all versions with the same seed can be compared in pairs. Seed 0 for the bootstrap (5,000 resamples of patients and seeds).

## Where each figure and table comes from

`report_figures` is `notebooks/report_figures.ipynb`; `*` stands for `spline_lr` and `xgboost`.

| Report | Made by | Reads |
|---|---|---|
| Fig. 1, data | `report_figures` | `data/` |
| Fig. 2, learning curves | `report_figures` | `results/al_final_spline_lr.csv`, `_reference.csv` |
| Fig. 3, what each strategy picks | `report_figures` | `results/al_final_spline_lr_segments.npz`, `data/` |
| Fig. 4, confidence intervals | `report_figures` | `results/al_final_spline_lr_segment_kl.npz` |
| Fig. 5, error analysis | `report_figures` | `results/al_final_spline_lr_segment_kl.npz`, `data/` |
| Fig. 6, spline LR and XGBoost | `report_figures` | `results/al_final_*.csv` |
| Table I, final runs, spline LR | `ALfinal.ipynb` (macro-F1: `report_figures`) | `results/al_final_spline_lr.csv` |
| Table II, hyperparameters | `models/Data_preparation_and_LogisticRegression.ipynb`, `models/XGBoost.ipynb` (LaTeX: `report_figures`) | `data/` |
| Table III, development steps | summary of `development/ALv1` to `ALv4` | `results/al_hard_*`, `al_soft*`, `al_stall_*`, `al_v4_*`, `start_check.csv`, `weighting_check.csv` |
| Table IV, reference models | `report_figures` | `results/al_final_*_reference.csv`, `al_final_spline_lr.csv` |
| Table V, final runs, XGBoost | `ALfinal.ipynb` (KL difference also in `report_figures`) | `results/al_final_xgboost.csv`, `al_final_*_segment_kl.npz` |
| Feature selection (Appendix A) | `models/Data_preparation_and_LogisticRegression.ipynb`, `scripts/select_features.py` | `data/` |
| Low-vote segments (Appendix A) | `development/LowVotes.ipynb` | `data/` |

## Development notebooks

These use a practice split of the training pool (4,457 pool and 991 evaluation segments). All settings were chosen here, before the final runs.

| Notebook | Table III | Question |
|---|---|---|
| `ALv1.ipynb` | v1–v2 | Does the simulation work? First learning curves |
| `ALv2.ipynb` | v1–v2 | Which strategy helps with one vote per pick? |
| `ALv3.ipynb` | v3.0–v3.4 | Are 2 votes per pick better, can relabeling be limited, and why does uncertainty sampling stall? |
| `ALv4.ipynb` | v3.0 (paired starts), v4.4–v4.6 | Do weighting, BADGE, or 2 votes per pick with revotes help? |
| `LowVotes.ipynb` | – | Should segments with 1–4 votes be added to the pool? |

They read saved runs, except `ALv1`, `ALv2` and `LowVotes`, which also train models themselves. The saved runs come from `scripts/al_runs.py` (5 to 50 min per command), `al_stall.py` and `al_v4.py`; the commands are at the top of each script. Unlike the final runs, `al_runs.py`, `al_stall.py` and the two small checks overwrite their result files.

The models were compared in `notebooks/models/`: logistic regression and spline LR, XGBoost, random forest, and all of them in `ModelComparison.ipynb`.

## Libraries

Versions are pinned in [requirements.txt](requirements.txt).

- **NumPy:** C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
- **pandas:** W. McKinney, "Data structures for statistical computing in Python," *Proc. 9th Python in Science Conf.*, pp. 56–61, 2010.
- **SciPy:** P. Virtanen et al., "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.
- **scikit-learn:** F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
- **XGBoost:** T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *Proc. 22nd ACM SIGKDD*, pp. 785–794, 2016.
- **Matplotlib:** J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.
- **seaborn:** M. L. Waskom, "seaborn: statistical data visualization," *JOSS*, vol. 6, no. 60, 3021, 2021.
- **joblib** (parallel runs) and **Jupyter** (notebooks).

The methods we build on (label uncertainty from Sheng et al., BADGE, out-of-sample scoring and others) are cited in the report.

## Acknowledgements and dataset citation

We thank Dr. Una Pale Simon for supervising the project, preparing the data and split, and designing and extracting the EEG features.

> J. Jing, Z. Lin, C. Yang, A. Chow, S. Dane, J. Sun, and M. B. Westover, "HMS – Harmful Brain Activity Classification," Kaggle, 2024. https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification

The data in `data/` are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
