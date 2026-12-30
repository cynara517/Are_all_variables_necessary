from pathlib import Path

from reproduce_fig3.fig3cd import PANEL, models_3d, scores

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def load_data():
    folder = Path(__file__).resolve().parent
    data = pd.read_csv(folder / "Unscaled_dataset.csv")
    raw = data.drop(columns="yield")
    x = ((raw - raw.mean()) / raw.std(ddof=1)).round(9)
    x["yield"] = data["yield"].round(2)
    x = x.dropna(subset=["yield"]).reset_index(drop=True)
    if x.shape != (3955, 121):
        raise ValueError("Unexpected data dimensions")
    order = PANEL + [c for c in raw if c not in PANEL]
    return x[order + ["yield"]]


def evaluate(train, test):
    results = []
    for p in (120, 30):
        cols = train.drop(columns="yield").columns[:p]
        scaler = StandardScaler().fit(train[cols])
        x_train = pd.DataFrame(scaler.transform(train[cols]), columns=cols)
        x_test = pd.DataFrame(scaler.transform(test[cols]), columns=cols)

        for name, model in models_3d(p).items():
            model.fit(x_train, train["yield"].to_numpy())
            pred = model.predict(x_test)
            results.append(scores(name, p, test["yield"].to_numpy(), pred))
    return pd.DataFrame(results).rename(columns={"group": "model"})


def figure_3a(data):
    runs = []
    for seed in range(42, 47):
        train, test = train_test_split(data, test_size=0.30, random_state=seed)
        runs.append(evaluate(train.sort_index(), test.sort_index()))

    table = pd.concat(runs, ignore_index=True)
    metrics = ["R2", "adjusted_R2", "RMSE", "MAE"]
    summary = table.groupby(["model", "p"], sort=False)[metrics].agg(["mean", "std"])
    print("Figure 3a")
    print(summary.to_string(float_format="{:.5f}".format))


if __name__ == "__main__":
    data = load_data()
    with threadpool_limits(limits=1):
        figure_3a(data)
