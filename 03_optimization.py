from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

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


def load_training_data():
    folder = Path(__file__).resolve().parent
    data = pd.read_csv(folder / "Unscaled_dataset.csv")
    plate = pd.read_csv(folder / "data_table.csv")

    raw = data.drop(columns="yield")
    scaled = ((raw - raw.mean()) / raw.std(ddof=1)).round(9)
    observed = data["yield"].notna()
    x = scaled.loc[observed].reset_index(drop=True)
    y = data.loc[observed, "yield"].reset_index(drop=True)

    keep = (plate.aryl_halide_number.notna() & plate.additive_number.notna()
            & plate.additive_number.ne(7))
    rows = plate.loc[keep].reset_index(drop=True)
    np.testing.assert_allclose(rows["yield"], y, atol=1e-9, rtol=0)

    ids = rows.additive_number.astype(int)
    train = ids.between(1, 15)
    if train.sum() != 2515 or ids[train].nunique() != 14:
        raise ValueError("Unexpected training split")
    return x.loc[train], y[train].round(2).to_numpy(), ids[train].to_numpy()


def optimize(x, y, folds):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "max_features": trial.suggest_categorical(
                "max_features", [1/3, 0.5, 0.75, 1.0]),
            "min_samples_leaf": trial.suggest_categorical(
                "min_samples_leaf", [1, 2, 4, 8]),
        }
        errors = []
        for train, valid in folds:
            model = RandomForestRegressor(
                **params, random_state=42, n_jobs=8
            )
            model.fit(x[train], y[train])
            pred = model.predict(x[valid])
            errors.append(np.mean((pred - y[valid]) ** 2))
        return float(np.sqrt(np.mean(errors)))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=30, n_jobs=1)
    return study


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    x, y, ids = load_training_data()
    folds = list(GroupKFold(n_splits=5).split(x, y, groups=ids))

    for features in (x, x[PANEL]):
        study = optimize(features.to_numpy(dtype=np.float32), y, folds)
        print("Descriptors", features.shape[1])
        print("Best parameters", study.best_params)
        print("CV RMSE", round(study.best_value, 6))
