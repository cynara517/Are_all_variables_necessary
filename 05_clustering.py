from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage

FEATURES = [
    "additive_surface_area", "additive_V1_intensity",
    "additive_.O1_electrostatic_charge", "additive_.C4_NMR_shift",
    "additive_E_LUMO", "additive_V1_frequency",
    "additive_.C3_electrostatic_charge", "additive_dipole_moment",
    "additive_.C4_electrostatic_charge", "additive_.C5_NMR_shift",
    "additive_.C5_electrostatic_charge", "additive_hardness",
    "additive_electronegativity",
]


def load_additives():
    folder = Path(__file__).resolve().parent
    data = pd.read_csv(folder / "Unscaled_dataset.csv")
    plate = pd.read_csv(folder / "data_table.csv")

    observed = data.dropna(subset=["yield"])
    keep = (plate.aryl_halide_number.notna() & plate.additive_number.notna()
            & plate.additive_number.ne(7))
    rows = plate.loc[keep]

    np.testing.assert_allclose(
        rows["yield"], observed["yield"], atol=1e-9, rtol=0
    )

    ids = rows.additive_number.astype(int).to_numpy()
    grouped = observed[FEATURES].groupby(ids)

    if grouped.ngroups != 22 or not grouped.nunique(
        dropna=False
    ).eq(1).all().all():
        raise ValueError("Inconsistent additive profiles")
    return grouped.first()


def cluster_additives(profiles):
    z = (profiles - profiles.mean()) / profiles.std(ddof=0)
    tree = linkage(z, method="ward", metric="euclidean")
    labels = cut_tree(tree, n_clusters=4).ravel()

    groups = [
        rows.index.tolist()
        for _, rows in profiles.groupby(labels)
    ]

    return sorted(groups, key=lambda group: (-len(group), group[0]))


if __name__ == "__main__":
    profiles = load_additives()
    groups = cluster_additives(profiles)

    for i, group in enumerate(groups, 1):
        print("Cluster", i, group)
