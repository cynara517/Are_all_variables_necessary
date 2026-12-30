from reproduce_fig3.fig3cd import PANEL, load_data, models_3d

import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

TRAIN_IDS = {1, 2, 3, 5, 6, 8, 9, 13, 14, 19, 21}
TEST_IDS = {4, 10, 11, 12, 15, 16, 17, 18, 20, 22, 23}


def load_split():
    x, y, ids = load_data()
    train = ids.additive.isin(TRAIN_IDS)
    test = ids.additive.isin(TEST_IDS)

    if not train.equals(ids.fig3d.eq("train")) or not test.equals(ids.fig3d.eq("test")):
        raise ValueError("Split differs from Figure 3d")

    if train.sum() != 1975 or test.sum() != 1980 or ids.additive.nunique() != 22:
        raise ValueError("Unexpected reaction or additive count")

    return x, y, ids, train, test


def explain(x, y, ids, train, test, p):
    order = PANEL + [name for name in x if name not in PANEL]
    cols = order[:p]

    scaler = StandardScaler().fit(x.loc[train, cols])

    x_train = pd.DataFrame(
        scaler.transform(x.loc[train, cols]), columns=cols
    )
    x_test = pd.DataFrame(
        scaler.transform(x.loc[test, cols]), columns=cols
    )

    model = models_3d(p)["RF"]
    model.fit(x_train, y[train].to_numpy())

    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )

    values = explainer.shap_values(x_test)

    return pd.DataFrame(
        values, columns=cols, index=ids.loc[test, "reaction_id"]
    )


def report(values):
    ranking = values.abs().mean().sort_values(ascending=False)

    print("Descriptors", len(ranking))
    print("Feature    Mean absolute SHAP")

    for rank, (name, score) in enumerate(ranking.head(10).items(), 1):
        print(rank, name, round(score, 4))

    ligand = values.filter(regex="^ligand_")

    print(
        "Ligand V3 rank",
        ranking.index.get_loc("ligand_V3_frequency") + 1
    )

    print(
        "Overall ligand contribution",
        round(ligand.sum(axis=1).abs().mean(), 4)
    )


if __name__ == "__main__":
    x, y, ids, train, test = load_split()

    for p in (120, 30):
        values = explain(x, y, ids, train, test, p)
        report(values)
