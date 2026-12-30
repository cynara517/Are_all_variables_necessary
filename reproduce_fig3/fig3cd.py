import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

PANEL = [
    "additive_surface_area", "additive_V1_intensity",
    "additive_.O1_electrostatic_charge", "additive_.C4_NMR_shift",
    "additive_E_LUMO", "additive_V1_frequency",
    "additive_.C3_electrostatic_charge", "additive_dipole_moment",
    "additive_.C4_electrostatic_charge", "additive_.C5_NMR_shift",
    "additive_.C5_electrostatic_charge", "additive_hardness",
    "additive_electronegativity", "aryl_halide_ovality",
    "aryl_halide_.H3_electrostatic_charge", "aryl_halide_V3_frequency",
    "aryl_halide_V3_intensity", "aryl_halide_dipole_moment",
    "aryl_halide_molecular_weight", "aryl_halide_.C1_NMR_shift",
    "aryl_halide_V1_intensity", "aryl_halide_.C2_NMR_shift",
    "aryl_halide_V2_intensity", "aryl_halide_.C3_NMR_shift",
    "aryl_halide_.C4_NMR_shift", "base_surface_area",
    "base_electronegativity", "base_.N1_electrostatic_charge",
    "ligand_.C10_NMR_shift", "ligand_V3_frequency",
]

TEST_C = (16, 17, 21, 22, 23, 20, 18, 19)
TEST_D = (4, 10, 11, 12, 15, 16, 17, 18, 20, 22, 23)
FOLDS_C = [(2, 10, 15), (1, 14, 9), (5, 8, 13), (6, 3, 12), (4, 11)]


def load_data():
    folder = Path(__file__).resolve().parent
    design = pd.read_csv(folder / "Unscaled_dataset.csv")
    plate = pd.read_csv(folder / "data_table.csv")

    raw = design.drop(columns="yield")
    scaled = ((raw - raw.mean()) / raw.std(ddof=1)).round(9)
    observed = design["yield"].notna()
    x = scaled.loc[observed].reset_index(drop=True)
    y = design.loc[observed, "yield"].reset_index(drop=True)

    keep = (plate.aryl_halide_number.notna() & plate.additive_number.notna()
            & plate.additive_number.ne(7))
    rows = plate.loc[keep].reset_index(drop=True)
    np.testing.assert_allclose(rows["yield"], y, atol=1e-9, rtol=0)
    ids = pd.DataFrame({
        "reaction_id": [f"P{p}-R{r}-C{c}" for p, r, c in zip(rows.plate, rows.row, rows.col)],
        "additive": rows.additive_number.astype(int),
    })
    if x.shape != (3955, 120) or not ids.reaction_id.is_unique or not np.isfinite(x).all().all():
        raise ValueError("Unexpected descriptor table or duplicate reaction IDs")
    ids["fig3c"] = np.where(ids.additive.isin(TEST_C), "test", "train")
    ids["fig3d"] = np.where(ids.additive.isin(TEST_D), "test", "train")
    fold = {a: i for i, group in enumerate(FOLDS_C) for a in group}
    ids["fig3c_validation_fold"] = ids.additive.map(fold).astype("Int64")
    if not ids.fig3c_validation_fold.isna().equals(ids.fig3c.eq("test")):
        raise ValueError("The five validation folds must cover only the 14 training additives")
    return x, y.round(2), ids


def models_3d(p):
    full = p == 120
    trees, depth = (498, 20) if full else (257, 21)
    iters, rate = (676, 0.120) if full else (901, 0.086)
    rounds, leaves, lr = (926, 27, 0.092) if full else (971, 32, 0.071)
    c, gamma = (83.33, 0.014) if full else (73.84, 0.056)
    a1, g1 = (0.001, 0.002) if full else (0.004, 0.015)
    a2, g2 = (0.0001, 0.001) if full else (0.002, 0.015)
    return {
        "RF": RandomForestRegressor(n_estimators=trees, max_depth=depth,
                                    random_state=42, n_jobs=1),
        "CatBoost": CatBoostRegressor(iterations=iters, depth=8, learning_rate=rate,
                                       random_state=42, thread_count=1, silent=True,
                                       allow_writing_files=False),
        "LightGBM": LGBMRegressor(n_estimators=rounds, num_leaves=leaves, learning_rate=lr,
                                  random_state=42, n_jobs=1, verbose=-1),
        "SVR": SVR(kernel="rbf", C=c, gamma=gamma),
        "KRR-1": KernelRidge(kernel="rbf", alpha=a1, gamma=g1),
        "KRR-2": KernelRidge(kernel="rbf", alpha=a2, gamma=g2),
    }


def scores(label, p, actual, predicted):
    n = len(actual)
    r2 = r2_score(actual, predicted)
    return dict(group=label, p=p, n=n, R2=r2,
                adjusted_R2=1 - (1 - r2) * (n - 1) / (n - p - 1),
                RMSE=root_mean_squared_error(actual, predicted),
                MAE=mean_absolute_error(actual, predicted))


def fit_panel(panel, x, y, ids):
    is_c = panel == "3c"
    test = ids["fig" + panel].eq("test")
    train = ~test
    if test.sum() != (1440 if is_c else 1980) or not ids.additive[test].value_counts().eq(180).all():
        raise ValueError(f"Incorrect test split for Figure {panel}")
    print(f"Figure {panel}    train {train.sum()}    test {test.sum()}", flush=True)
    test_additives = ids.loc[test, "additive"].to_numpy()
    actual = y[test].to_numpy()
    results = []
    for p in (120, 30):
        if is_c:
            trees, depth = (108, 30) if p == 120 else (100, 22)
            models = {"RF": RandomForestRegressor(
                n_estimators=trees, max_depth=depth, max_features=1/3,
                min_samples_leaf=2, random_state=42, n_jobs=8)}
            features = x if p == 120 else x[PANEL]
            x_train = features.loc[train].to_numpy(dtype=np.float32)
            x_test = features.loc[test].to_numpy(dtype=np.float32)
        else:
            order = PANEL + [name for name in x if name not in PANEL]
            cols = order[:p]
            scaler = StandardScaler().fit(x.loc[train, cols])
            x_train = pd.DataFrame(scaler.transform(x.loc[train, cols]), columns=cols)
            x_test = pd.DataFrame(scaler.transform(x.loc[test, cols]), columns=cols)
            models = models_3d(p)

        for name, model in models.items():
            model.fit(x_train, y[train].to_numpy())
            pred = model.predict(x_test)
            if is_c:
                for additive in TEST_C:
                    mask = test_additives == additive
                    results.append(scores(str(additive), p, actual[mask], pred[mask]))
            results.append(scores("Pooled" if is_c else name, p, actual, pred))

    table = pd.DataFrame(results).sort_values("group", key=lambda col: pd.factorize(col)[0],
                                              kind="stable", ignore_index=True)
    print(table.to_string(index=False, float_format="{:.3f}".format), flush=True)


if __name__ == "__main__":
    x, y, ids = load_data()
    with threadpool_limits(limits=1):
        for panel in ("3c", "3d"):
            fit_panel(panel, x, y, ids)
