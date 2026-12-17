# Data

These files are **derived from the HMS – Harmful Brain Activity Classification dataset** (Jing et al., Kaggle, 2024). They contain no raw EEG or spectrogram recordings.

- **Source:** https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification
- **License:** the Kaggle data page lists the dataset under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The files here are shared under the same license: credit the authors, non-commercial use only.
- **Segment selection, train/test split and feature extraction:** Dr. Una Pale Simon, Neurointensive Care Unit, University Hospital Zurich.

## Files

All tables have one row per segment (17,089 segments, 1,950 patients) and are joined on `segment_id`.

| File | Size | Content |
|---|---|---|
| `features.csv` | 14.8 MB | 94 features per segment: 74 from the raw 50 s EEG (`eeg_*`), 20 from the 10-minute spectrogram (`spect_*`) |
| `feature_descriptions.csv` | 9 KB | name, group, time window and description of every feature |
| `label.csv` | 0.5 MB | expert votes per class, number of votes, majority class |
| `train_test.csv` | 0.5 MB | split group of every segment |
| `source_tracking.csv` | 0.8 MB | the EEG and spectrogram each segment comes from in the Kaggle data (not used by the code) |

Patient, EEG and spectrogram IDs are the anonymous IDs of the Kaggle dataset.

## Changes to the original data

1. **One segment per EEG recording.** The original `train.csv` has several time points per `eeg_id`; the one with the most votes is kept.
2. **Features instead of signals.** Missing samples are linearly interpolated, the 19 channels are converted to an 18-channel double-banana montage, band-pass filtered (0.5–40 Hz, 4th-order zero-phase Butterworth) and notch-filtered at 60 Hz. The 94 features are then computed per segment. The report's Appendix A has the details.
3. **Split by patient,** in the column `group` of `train_test.csv`. About 20% of the patients are held out for testing.

| `group` | Segments | Meaning |
|---|---|---|
| `train_pool` | 5,569 | other patients, at least 5 votes: the pool for training and active learning |
| `test` | 1,155 | held-out patients, at least 10 votes: the test set |
| `excluded_low_votes` | 7,908 | other patients, 1–4 votes: only used in `notebooks/development/LowVotes.ipynb` |
| `excluded_test_patient` | 2,457 | held-out patients, fewer than 10 votes: never used |

The feature extraction was done by our supervisor and its code is not part of this repository. The raw recordings can be downloaded from the Kaggle page above after accepting the competition rules; `source_tracking.csv` links every segment to them.

## Citation

> J. Jing, Z. Lin, C. Yang, A. Chow, S. Dane, J. Sun, and M. B. Westover, "HMS – Harmful Brain Activity Classification," Kaggle, 2024. https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification

> J. Jing et al., "Development of expert-level classification of seizures and rhythmic and periodic patterns during EEG interpretation," *Neurology*, vol. 100, no. 17, pp. e1750–e1762, 2023.
