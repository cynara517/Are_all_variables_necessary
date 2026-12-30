from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

TARGET = "additive_.C3_NMR_shift"

FEATURES = [
    "additive_surface_area",
    "additive_V1_intensity",
    "additive_.O1_electrostatic_charge",
    "additive_.C4_NMR_shift",
    "additive_E_LUMO",
    "additive_V1_frequency",
    "additive_.C3_electrostatic_charge",
    "additive_dipole_moment",
    "additive_.C4_electrostatic_charge",
    "additive_.C5_NMR_shift",
    "additive_.C5_electrostatic_charge",
    "additive_hardness",
    "additive_electronegativity",
]


def load_data():
    folder = Path(__file__).resolve().parent
    design = pd.read_csv(folder / "Unscaled_dataset.csv")
    plate = pd.read_csv(folder / "data_table.csv")

    keep = (
        plate.aryl_halide_number.notna()
        & plate.additive_number.notna()
        & plate.additive_number.ne(7)
    )

    rows = plate.loc[keep]
    observed = design["yield"].notna()

    np.testing.assert_allclose(
        rows["yield"],
        design.loc[observed, "yield"],
        atol=1e-9,
        rtol=0
    )

    raw = design.drop(columns="yield")

    if len(set(FEATURES)) != 13 or len(FEATURES) != 13 or TARGET in FEATURES:
        raise ValueError("Invalid input descriptors")

    scaled = ((raw - raw.mean()) / raw.std(ddof=1)).round(9)

    ids = rows.additive_number.astype(int).to_numpy()
    profiles = raw.loc[observed, FEATURES + [TARGET]].groupby(ids)

    if profiles.ngroups != 22 or not profiles.nunique().eq(1).all().all():
        raise ValueError("Inconsistent additive profiles")

    return raw, scaled.loc[observed], ids, profiles.first()


def pearson(data):
    print("Component       |r| >= 0.80   r² >= 0.80")

    for group in ("additive", "aryl_halide", "base", "ligand"):
        block = data.filter(regex=f"^{group}_")

        corr = block.corr(method="pearson").to_numpy()

        r = corr[np.triu_indices(len(corr), k=1)]

        print(group, (abs(r) >= 0.80).sum(), (r**2 >= 0.80).sum())


def original_equation(raw, data, ids, profiles):
    model = Ridge(alpha=1).fit(data[FEATURES], data[TARGET])

    pred = (
        model.predict(data[FEATURES]) * raw[TARGET].std()
        + raw[TARGET].mean()
    )

    ppm = pd.Series(pred).groupby(ids).first()

    print("Intercept", round(model.intercept_, 4))

    print(pd.Series(model.coef_, index=FEATURES).round(4))

    print("Additive 1", round(ppm.loc[1], 2), "ppm")

    print(
        "MAE",
        round(mean_absolute_error(profiles[TARGET], ppm), 2),
        "ppm"
    )


if __name__ == "__main__":
    raw, data, ids, profiles = load_data()
    pearson(data)
    original_equation(raw, data, ids, profiles)
