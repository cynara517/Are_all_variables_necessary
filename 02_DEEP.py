from pathlib import Path

import pandas as pd
from sklearn.feature_selection import mutual_info_regression


def load_data(folder):
    data = pd.read_csv(folder / "Unscaled_dataset.csv")
    groups = pd.read_csv(folder / "groups" / "membership.csv", keep_default_na=False)
    raw = data.drop(columns="yield")
    scaled = ((raw - raw.mean()) / raw.std(ddof=1)).round(9)
    observed = data["yield"].notna()
    y = data.loc[observed, "yield"].round(2)
    if set(groups.feature) != set(raw.columns):
        raise ValueError("Descriptor names do not match")
    return raw.loc[observed], scaled.loc[observed], y, groups


def nominate(x, y, groups):
    scores = mutual_info_regression(x, y, discrete_features=False,
                                    n_neighbors=3, random_state=42)
    mi = pd.Series(scores, index=x.columns)
    pool = set(groups.loc[groups.chain == "", "feature"])
    grouped = groups[groups.chain != ""]
    for chain, rows in grouped.groupby("chain", sort=False):
        winner = mi[mi.index.isin(rows.feature)].idxmax()
        pool.add(winner)
        print(chain, winner, round(mi[winner], 6))
    print("Candidates", len(pool))
    return pool, mi


def orbital_check(raw, names):
    if not set(names).issubset(raw.columns):
        return False
    homo, lumo, chi, eta = raw[names].drop_duplicates().to_numpy().T
    err_chi = abs(chi + (homo + lumo) / 2)
    err_eta = abs(eta - (lumo - homo) / 2)
    return round(max(err_chi.max(), err_eta.max()), 12) <= 0.005


def screen(raw, x, groups, pool, mi):
    corr = x.corr().abs()
    kept = set()
    for component, rows in groups.groupby("component", sort=False):
        active = pool.intersection(rows.feature)
        edges = {v: {u for u in active if u != v and corr.at[v, u] >= 0.80}
                 for v in active}
        fixed = {v for v in active if not edges[v]}
        kept.update(fixed)
        active -= fixed

        fields = ["E_HOMO", "E_LUMO", "electronegativity", "hardness"]
        names = [f"{component}_{field}" for field in fields]
        homo, lumo, chi, eta = names
        verified = {lumo, eta} <= fixed and orbital_check(raw, names)

        while active:
            direct = {v: edges[v] & active for v in active}
            pair = (verified and direct.get(homo) == {chi}
                    and direct.get(chi) == {homo})

            def rank(v):
                overlap = max((corr.at[v, u] for u in fixed), default=0)
                return (-len(direct[v]), pair and v == homo, overlap,
                        -mi[v], x.columns.get_loc(v))

            winner = min(active, key=rank)
            kept.add(winner)
            covered = {winner} | direct[winner]
            for u in direct[winner]:
                covered.update(direct[u])
            active -= covered

    return [v for v in x.columns if v in kept]


if __name__ == "__main__":
    raw, x, y, groups = load_data(Path(__file__).resolve().parent)
    pool, mi = nominate(x, y, groups)
    selected = screen(raw, x, groups, pool, mi)
    print("Selected", len(selected))
    print(*selected, sep="\n")
