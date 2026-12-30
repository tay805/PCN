# PCN: A Pan-Cancer Survival Network

Code, data and per-fold results for the paper *A Pan-Cancer Survival Network: Pooled vs. Single-Cancer Models for Survival Prediction*. To cite this work, see [CITATION.md](CITATION.md).

PCN is a discrete-time survival network trained jointly on several TCGA cancer types. It has shared encoders for clinical variables and Hallmark pathway scores, and a cancer-specific baseline hazard and linear risk term for each cancer. The pipeline compares PCN with classical and deep baselines, each trained per cancer and on the pooled cohorts with the same folds. It also produces a learning curve over training-set size and five repeats of cross-validation.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | The seven executed Colab notebooks, with their outputs |
| `calsurv_lib.py` | Data loading, features, per-cohort models, baselines, metrics and resumable I/O |
| `calsurv2.py` | Pan-cancer model (PCN), pooled baselines, learning-curve and repeated-CV helpers |
| `config.json` | Frozen experiment configuration (cohorts, seeds, folds, model settings) |
| `processed/<COHORT>/` | Model-ready data for each cohort (see [Data](#data)) |
| `results/<COHORT>/<method>/fold<k>.json` | Test and validation metrics for every cohort, method and fold |
| `tables/`, `figures/` | Tables and figures written by the `Results` notebook |
| `logs/` | Run logs written by the training notebooks |
| `scripts/` | Scripts that rebuild the paper's tables, figures and reported numbers from `results/`; `scripts/figsrc/fig_arch.tex` is the source of the architecture figure |

## Data

Five TCGA cohorts are used: BLCA, BRCA, HNSC, KIRC and LUAD (3,038 patients). The endpoint is overall survival.

| Source | Used for |
|---|---|
| TCGA Pan-Cancer Clinical Data Resource (Liu et al., *Cell* 2018), via UCSC Xena | Overall survival time and event, age, sex, stage, grade |
| UCSC Xena TCGA `HiSeqV2` (log2(RSEM+1)) | Gene expression of primary tumours |
| MSigDB Hallmark gene sets, release 2023.2 (Liberzon et al., *Cell Systems* 2015) | 50 pathway definitions |

`processed/<COHORT>/` contains:

- `clinical.parquet`: age, sex, stage and grade, indexed by TCGA patient barcode.
- `genes.parquet`: expression of the 4,193 Hallmark genes found in the data.
- `labels.parquet`: survival time (days) and event indicator.
- `pathways.json`: Hallmark gene sets restricted to the genes present.
- `folds.json`: the frozen main 5-fold split. Each fold has `train`, `val` (15% of the training part) and `test` indices, stratified by event status.
- `folds_rep1.json` to `folds_rep4.json`: the four additional independent 5-fold splits used for repeated cross-validation.

Raw downloads are not included. The `Data` notebook downloads them automatically from the URLs in `calsurv_lib.py`. The TCGA and MSigDB data remain subject to the terms of their original providers.

## Requirements

The notebooks were run on Google Colab (CPU runtime). They need Python 3 with:

```
numpy pandas scipy pyarrow matplotlib torch scikit-survival
```

`scikit-survival` is installed by the first cell of each notebook if it is missing. `gseapy` is used only as a fallback if the MSigDB download fails.

## Running the notebooks

Each notebook starts with a setup cell that sets the project folder `PROJ`, where all data, results, checkpoints and logs are stored.

- **On Colab:** the notebook mounts Google Drive and uses `PROJ = /content/gdrive/MyDrive/USE_YOUR_PATH`. Copy this repository to a folder in your Drive and replace `USE_YOUR_PATH` in the first cell of each notebook with that folder's path.
- **Elsewhere:** set the environment variable `CALSURV_PROJ` to the path of this repository before starting Jupyter.

Every notebook is resumable. Each unit of work (cohort, method, fold) writes its own result file atomically, and finished units are skipped when a notebook is run again. Long trainings save checkpoints, including random-number state, so an interrupted run continues where it stopped.

Each notebook writes `calsurv_lib.py` (and, where needed, `calsurv2.py`) to the working directory in its first cells. They are identical to the files in this repository.

### Order

Run the notebooks in this order: `Data` → `Baselines` → `CalSurv` → `PanCancer` → `LearningCurve` → `RepeatedCV` → `Results`.

During the original run, a scaling bug that affected one fold (KIRC, fold 0) was fixed and the affected results were recomputed. The released code includes the fix, and all stored results were produced with it.

### Notebook steps

**`Data.ipynb`: data preparation**
1. Writes `config.json` if it does not exist (otherwise the existing one is kept frozen).
2. Checks that the download URLs are reachable.
3. Downloads the survival table, the Hallmark gene sets and the `HiSeqV2` expression matrix for each cohort into `raw/`.
4. For each cohort, keeps patients with a primary-tumour expression profile and a positive survival time, and parses age, sex, stage and grade.
5. Writes `processed/<COHORT>/` and the frozen main folds (`folds.json`, seed 2026).
6. Writes a cohort summary (patients, events, censoring, median observed time, missing stage) to `tables/table1_cohorts.csv`.

**`Baselines.ipynb`: per-cohort baselines**
1. Loads the frozen configuration.
2. For each of the 5 cohorts and 5 folds, trains six baselines on that cohort only:
   - `cox_clinical`: Cox model on clinical variables (ridge penalty);
   - `cox_en`: elastic-net Cox on clinical variables and pathway scores, with the penalty chosen on the validation split;
   - `rsf`: random survival forest;
   - `gbsa`: gradient-boosted Cox;
   - `deepsurv`: DeepSurv;
   - `deephit`: DeepHit.
3. Features are standardised on the training split only. Missing values are filled and flagged.
4. Writes predicted survival curves and metrics to `results/<COHORT>/<method>/fold<k>.json`.

**`CalSurv.ipynb`: per-cohort network with calibration losses**
1. Trains a per-cohort network (`calsurv_<fusion>_x<λ_xcal>_b<λ_brier>`) on every cohort and fold, over the grid fusion ∈ {gate, concat}, X-CAL weight ∈ {0, 5, 20, 50} and Brier weight ∈ {0, 1}.
2. For the likelihood-only models (`x0_b0`), also fits a post-hoc recalibration on the validation split (`*_posthoc`).
3. These runs are used for the paper's analysis of calibration-aware training.

**`PanCancer.ipynb`: pooled baselines and PCN**
1. For each fold, builds the pooled training set from the five cohorts' training splits. Every scaling statistic is fitted on each cohort's own training split.
2. Trains four pooled baselines with cancer-type indicators: `pool_cox_clinical`, `pool_cox_en`, `pool_rsf` and `pool_deepsurv` (the pooled DeepSurv uses a partial likelihood stratified by cancer type).
3. Trains the PCN variants:
   - `pan_anchor`: the full model (PCN), with five random seeds `pan_anchor`, `pan_anchor_s1`, …, `pan_anchor_s4`;
   - `pan`: without the cancer-specific linear term;
   - `pan_off`: linear term replaced by a fixed elastic-net Cox offset;
   - `pan_off_cal`: `pan_off` with X-CAL and Brier calibration losses.
4. Averages the survival curves of the five seeds into the ensemble `pan_anchor_ens5`.
5. Results are stored per cohort, so every pooled model is evaluated on exactly the same test patients as the per-cohort models.

**`LearningCurve.ipynb`: learning curve**
1. For each fold, draws stratified subsamples of 25%, 50%, 75% and 100% of each cohort's training split. Validation and test splits are unchanged.
2. Trains per-cohort `cox_en`, `rsf` and `deepsurv` on each cohort's subsample, and pooled `pool_cox_en`, `pool_rsf`, `pool_deepsurv` and `pan_anchor` on the union of the subsamples.
3. Results are stored as `lc<percent>__<method>`.

**`RepeatedCV.ipynb`: repeated cross-validation**
1. Creates four further independent 5-fold splits (`folds_rep1.json` to `folds_rep4.json`, seeds 2026 + 1000·r).
2. On each, trains per-cohort `cox_clinical`, `cox_en`, `rsf` and `deepsurv`, and pooled `pool_cox_en`, `pool_rsf`, `pool_deepsurv` and `pan_anchor` (single seed).
3. Results are stored as `rep<r>__<method>`. Together with the main split, this gives 125 cohort–fold pairs per model.

**`Results.ipynb`: aggregation**
1. Collects every result file into `tables/all_fold_metrics.csv` and checks that every method has all 25 main-split units.
2. Writes the summary tables (concordance, integrated Brier score, calibration tests, pooling gains, ablation, statistical tests, learning curve, repeated cross-validation) to `tables/`.
3. Writes the figures to `figures/`.

## Metrics

Every model's risk score is the negative restricted mean survival time of its predicted curve. Reported metrics are Harrell's and Uno's concordance, Antolini's time-dependent concordance, the integrated Brier score, D-calibration, and 1-calibration at three and five years. Each `fold<k>.json` holds these for the `test` and `val` splits.

## Reproducing the paper's tables and figures

The stored results are enough to rebuild every table, figure and number in the paper without retraining:

```
python scripts/make_numbers.py . out
python scripts/make_figures.py . out
```

This writes the paper's tables to `out/tables/` (including the per-cohort table of C-index differences with 95% bootstrap intervals over the 25 repeated cross-validation folds of each cohort), the forest plot and learning curve to `out/figures/`, and every reported number to `out/numbers.json`. The architecture figure is drawn from `scripts/figsrc/fig_arch.tex` with `pdflatex` (TikZ). The `Results` notebook can also be run directly on this repository, because it reads only the JSON result files.

The saved survival curves (`.npz`) and model checkpoints are not included because of their size. A notebook run on this repository therefore retrains every unit from scratch instead of skipping it.

## Method names used in the code

| Name in code | Model in the paper |
|---|---|
| `pan_anchor_ens5` | PCN (5-seed ensemble) |
| `pan_anchor` | PCN (single seed) |
| `pan`, `pan_off`, `pan_off_cal` | PCN ablation variants |
| `pool_*` | Pooled baselines |
| `cox_clinical`, `cox_en`, `rsf`, `gbsa`, `deepsurv`, `deephit` | Per-cohort baselines |
| `calsurv_*` | Per-cohort network used for the calibration-loss analysis |

## License

The code is released under the MIT License (see `LICENSE`). The TCGA and MSigDB data are subject to the terms of their providers.
