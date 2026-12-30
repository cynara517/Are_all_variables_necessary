# DEEP

**Descriptor-Economy Essential-Variables Paradigm**

How many molecular descriptors do we need to predict the yield of a Buchwald–Hartwig amination? This repository accompanies our study of that question using the reaction screen reported by [Ahneman et al.](https://doi.org/10.1126/science.aar5169).

The analysis compares **120 descriptors with a fixed set of 30**. They describe molecular properties such as surface area, atomic properties such as NMR chemical shifts, and vibrational frequencies and intensities.

| Reaction component | Original descriptors | Selected descriptors |
|---|---:|---:|
| Additive | 19 | 13 |
| Aryl halide | 27 | 12 |
| Base | 10 | 3 |
| Ligand | 64 | 2 |
| **Total** | **120** | **30** |

## Reproduce Figures 3c and 3d

### 1. Set up Python

Use a fresh Python 3.11 environment. Run the commands from the repository root.

```bash
python -m pip install numpy==2.4.6 pandas==2.3.3 scipy==1.17.1 scikit-learn==1.9.0 threadpoolctl==3.6.0
python -m pip install optuna==4.3.0 catboost==1.2.8 lightgbm==4.7.0 shap==0.51.0
```

### 2. Download the data

Download the two CSV files from the [Doyle Lab repository](https://github.com/doylelab/rxnpredict). Keep the original filenames and row order.

| File | Contents |
|---|---|
| [Unscaled_dataset.csv](https://github.com/doylelab/rxnpredict/blob/master/Response/Unscaled_dataset.csv) | The 120 descriptors and reaction yields |
| [data_table.csv](https://github.com/doylelab/rxnpredict/blob/master/data_table.csv) | Plate positions, component IDs and yields |

Place both files in `reproduce_fig3/`. To run scripts 01–05, also place a copy of each file in the repository root. Script 06 reads the copies in `reproduce_fig3/`.

The three plates have 4,608 positions, including controls. The plate table contains 4,599 records. The modeling design covers 3,960 combinations of 22 additives, 15 aryl halides, 3 bases and 4 ligands. Five combinations lack a reported yield, leaving 3,955 reactions, including 236 measured zero yields. The scripts preserve the original additive IDs and exclude ID 7.

### 3. Run the comparison

```bash
python reproduce_fig3/fig3cd.py
```

This command fits the models for both figures using the specified parameters. You can run it independently of the numbered scripts. All scripts read local files and print results to the terminal.

| Figure | Training set | Test set | What to look for |
|---|---|---|---|
| 3c | 14 additives, 2,515 reactions | 8 additives, 1,440 reactions | Random forest scores for each held-out additive and for all test reactions pooled |
| 3d | 11 additives, 1,975 reactions | 11 additives, 1,980 reactions | Scores for six model configurations on the same test reactions |

For a quick check, the Figure 3c `Pooled` rows give test R² values of **0.810** and **0.780** for 120 and 30 descriptors, respectively. The Figure 3d `RF` rows give **0.660** and **0.783**. RMSE and MAE are in yield percentage points.

## Four-step descriptor analysis and selection

1. **Measure correlations.** Calculate Pearson correlations between pairs of descriptors for each reaction component.
2. **Examine information overlap.** Use ridge regression to reconstruct the additive C3 NMR chemical shift from 13 other additive descriptors. The script reports the fitted coefficients and the in-sample error, counting each additive once.
3. **Select representatives.** Start from the groups in [`groups/membership.csv`](groups/membership.csv). Select the descriptor with the highest mutual information with yield in each group. Retain ungrouped descriptors as candidates.
4. **Screen the candidates.** Check correlations among the 44 candidates within each component and retain 30 descriptors.

In the supplied group table, a descriptor can belong to more than one group. A blank `chain` entry marks an ungrouped descriptor. The selection script reads these assignments directly. The prediction scripts use the fixed descriptor sets and the column order for each figure.

## Run individual analyses

| Command | Output |
|---|---|
| `python 01_descriptor_analysis.py` | Pair counts for Figure 2b and the ridge reconstruction of the additive C3 shift |
| `python 02_DEEP.py` | Group representatives, mutual information scores and the final 30 descriptor names |
| `python 03_optimization.py` | Best random forest parameters and validation RMSE for Figure 3c. [Optuna](https://optuna.org/) runs 30 trials per descriptor set with five folds grouped by training additive. |
| `python 04_prediction.py` | Mean and sample standard deviation of the Figure 3a scores over five random 70/30 reaction splits |
| `python 05_clustering.py` | Four groups of additive IDs for Figure 3f, using Ward clustering with Euclidean distances on 13 standardized descriptors |
| `python 06_interpretation.py` | Top ten descriptors by mean absolute [SHAP](https://github.com/shap/shap) value, ligand V3 frequency rank and overall ligand contribution for Figure 4d |

Figures 3a and 3d compare random forest, CatBoost, LightGBM, support vector regression and kernel ridge regression. The two kernel ridge configurations (`KRR-1` and `KRR-2`) use the same radial basis function kernel with different hyperparameters.

## Data sources and license

[Dataset references and DOIs](data/README.md) cover all four datasets discussed in the study. The scripts here use the Buchwald–Hartwig amination dataset. The [Doyle Lab repository](https://github.com/doylelab/rxnpredict) also provides the original descriptor generation code.

The code is available under the [MIT License](LICENSE).
