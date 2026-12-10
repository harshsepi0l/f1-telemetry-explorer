"""Tire degradation models for the kept laps of each race, scored on held-out stints."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import race_data

SEED = 735
MIN_STINTS = 8
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FEATURES = ["hard", "soft", "tyre_age", "lap_number"]


def prepare(race_df):
    df = race_df[race_data.kept(race_df)].copy()
    df["hard"] = (df.compound == "HARD").astype(int)
    df["soft"] = (df.compound == "SOFT").astype(int)
    return df


class Baseline:
    def fit(self, df):
        self.means = df.groupby("compound").rel_time.mean()
        self.overall = df.rel_time.mean()
        return self

    def predict(self, df):
        return df.compound.map(self.means).fillna(self.overall).to_numpy()


def powers(age, train_age, degree):
    """Powers of standardized tyre_age; raw age**4 reaches ~10**7 and makes the least-squares fit unstable."""
    z = (age - train_age.mean()) / train_age.std()
    return z[:, None] ** np.arange(1, degree + 1)


class Poly:
    """Linear in the compound dummies and lap_number, with tyre_age expanded by tire_features."""

    def __init__(self, size=1):
        self.size = size

    def setup(self, age):
        self.train_age = age

    def tire_features(self, age):
        return powers(age, self.train_age, self.size)

    def design(self, df):
        age = df.tyre_age.to_numpy(float)
        return np.column_stack([df.hard, df.soft, self.tire_features(age), df.lap_number])

    def fit(self, df):
        self.setup(df.tyre_age.to_numpy(float))
        self.reg = LinearRegression().fit(self.design(df), df.rel_time)
        return self

    def predict(self, df):
        return self.reg.predict(self.design(df))


class RBF(Poly):
    """HW08 RBF: M random training values as centers, width L = median point-to-center distance."""

    def setup(self, age):
        values = np.unique(age)
        self.centers = values[np.random.default_rng(SEED).permutation(len(values))[:self.size]]
        self.L = np.median(np.abs(age[:, None] - self.centers))

    def tire_features(self, age):
        return np.exp(-(age[:, None] - self.centers) ** 2 / self.L ** 2)


MODELS = {
    "baseline": (lambda size: Baseline(), [None]),
    "linear": (lambda size: Poly(1), [1]),
    "poly": (Poly, [1, 2, 3, 4]),
    "rbf": (RBF, [2, 3, 4, 5, 6, 7, 8]),
}


def mae(model, train, test):
    return np.mean(np.abs(test.rel_time.to_numpy() - model.fit(train).predict(test)))


def split(df, seed=SEED):
    rng = np.random.RandomState(seed)
    stints = df.stint.unique()
    test = rng.choice(stints, size=len(stints) // 4, replace=False)
    rest = stints[~np.isin(stints, test)]
    val = rng.choice(rest, size=len(rest) // 4, replace=False)
    return df[df.stint.isin(rest) & ~df.stint.isin(val)], df[df.stint.isin(val)], df[df.stint.isin(test)]


def select(kind, train, val):
    build, sizes = MODELS[kind]
    scores = [mae(build(size), train, val) for size in sizes]
    return sizes[int(np.argmin(scores))]


def stint_split(df, seed=SEED):
    train, val, test = split(df, seed)
    trval = pd.concat([train, val])
    row = {"race": df.race.iloc[0], "kept laps": len(df), "stints": df.stint.nunique()}
    for kind, (build, sizes) in MODELS.items():
        size = select(kind, train, val)
        row[f"{kind} size"] = size
        row[f"{kind} MAE"] = mae(build(size), trval, test)
    coef = LinearRegression().fit(trval[FEATURES], trval.rel_time).coef_
    row["tire s/lap"], row["fuel s/lap"] = coef[2], coef[3]
    row["tire s/lap without lap number"] = LinearRegression().fit(trval[FEATURES[:3]], trval.rel_time).coef_[2]
    row["corr(tyre_age, lap_number)"] = df.tyre_age.corr(df.lap_number)
    return row


def stint_split_table(dfs):
    table = pd.DataFrame([stint_split(df) for df in dfs])
    table = table.rename(columns={"poly size": "poly degree", "rbf size": "RBF M", "rbf MAE": "RBF MAE"})
    return table[["race", "kept laps", "stints", "baseline MAE", "linear MAE", "poly degree", "poly MAE",
                  "RBF M", "RBF MAE", "tire s/lap", "fuel s/lap", "tire s/lap without lap number", "corr(tyre_age, lap_number)"]]


def seed_noise(dfs, seeds=range(SEED, SEED + 20)):
    """Held-out stint MAE of every model for each race under 20 split seeds."""
    rows = [{"seed": seed, **stint_split(df, seed)} for seed in seeds for df in dfs]
    table = pd.DataFrame(rows).rename(columns={"rbf MAE": "RBF MAE"})
    return table[["race", "seed", "baseline MAE", "linear MAE", "poly MAE", "RBF MAE"]]


def leave_one_race_out(dfs):
    rows = []
    for i, test in enumerate(dfs):
        train = pd.concat(dfs[:i] + dfs[i + 1:])
        train = train.assign(stint=train.race + "/" + train.stint)
        degree = select("poly", *split(train)[:2])
        rows.append({"race": test.race.iloc[0], "test laps": len(test),
                     "baseline MAE": mae(Baseline(), train, test),
                     "linear MAE": mae(Poly(1), train, test),
                     "poly degree": degree, "poly MAE": mae(Poly(degree), train, test)})
    return pd.DataFrame(rows)


def tire_curve(race_df, compound, degree=None):
    """Fuel-corrected laps and fitted tire curve for one compound, or None below MIN_STINTS stints."""
    df = prepare(race_df)
    if degree is None:
        degree = select("poly", *split(df)[:2])
    laps = df[df.compound == compound]
    if laps.stint.nunique() < MIN_STINTS:
        return None
    age = laps.tyre_age.to_numpy(float)
    reg = LinearRegression().fit(np.column_stack([powers(age, age, degree), laps.lap_number]), laps.rel_time)
    fuel = reg.coef_[-1]
    corrected = laps.rel_time - fuel * laps.lap_number
    points = pd.DataFrame({"driver": laps.driver, "stint": laps.stint, "tyre_age": laps.tyre_age,
                           "time_s": corrected - corrected.mean()})
    grid = np.linspace(age.min(), age.max(), 100)
    fit = reg.intercept_ + powers(grid, age, degree) @ reg.coef_[:-1]
    curve = pd.DataFrame({"tyre_age": grid, "time_s": fit - corrected.mean()})
    return points, curve


def tables():
    dfs = [prepare(race_data.clean(race)) for race in race_data.RACES]
    return stint_split_table(dfs), leave_one_race_out(dfs), seed_noise(dfs)


def write(out_dir=RESULTS_DIR):
    out_dir.mkdir(exist_ok=True)
    split_table, loro_table, noise_table = tables()
    split_table.round(4).to_csv(out_dir / "stint_split.csv", index=False)
    loro_table.round(4).to_csv(out_dir / "leave_one_race_out.csv", index=False)
    noise_table.round(4).to_csv(out_dir / "seed_noise.csv", index=False)
    return split_table, loro_table, noise_table


if __name__ == "__main__":
    for table in write():
        print(table.round(3).to_string(index=False), end="\n\n")
