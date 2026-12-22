"""Split labeled TCEs by star and write a download sample."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
LABELED_PATH = ROOT / "data" / "tce_labeled.csv"
SPLITS_PATH = ROOT / "data" / "splits.csv"
SAMPLE_PATH = ROOT / "data" / "sample_stars.csv"
SEED = 42
FIRST_WAVE = 40
SAMPLE_CAP = 400


def star_table(tce):
    stars = (
        tce.groupby("kepid", as_index=False)
        .agg(n_tce=("tce_plnt_num", "size"), has_planet=("planet", "max"))
    )
    return stars


def assign_splits(stars):
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    trainval_idx, test_idx = next(gss_test.split(stars, groups=stars["kepid"]))
    trainval = stars.iloc[trainval_idx]
    test = stars.iloc[test_idx].copy()
    test["split"] = "test"

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    train_idx, val_idx = next(gss_val.split(trainval, groups=trainval["kepid"]))
    train = trainval.iloc[train_idx].copy()
    val = trainval.iloc[val_idx].copy()
    train["split"] = "train"
    val["split"] = "val"
    return pd.concat([train, val, test], ignore_index=True)


def take_stratified(pool, n, rng):
    if n <= 0 or pool.empty:
        return pool.iloc[0:0]
    n = min(n, len(pool))
    pos = pool[pool["has_planet"] == 1]
    neg = pool[pool["has_planet"] == 0]
    n_pos = min(len(pos), max(1, round(n * len(pos) / len(pool))) if len(pos) else 0)
    n_neg = min(len(neg), n - n_pos)
    if n_pos + n_neg < n:
        n_pos = min(len(pos), n - n_neg)
    chosen = pd.concat(
        [
            pos.sample(n=n_pos, random_state=rng) if n_pos else pos.iloc[0:0],
            neg.sample(n=n_neg, random_state=rng) if n_neg else neg.iloc[0:0],
        ]
    )
    return chosen


def sample_stars(stars):
    parts = []
    for split, frac in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        pool = stars[stars["split"] == split]
        n_cap = max(1, round(SAMPLE_CAP * frac))
        n_wave = max(1, round(FIRST_WAVE * frac))
        cap = take_stratified(pool, n_cap, SEED)
        wave_ids = set(take_stratified(cap, n_wave, SEED)["kepid"])
        cap = cap.copy()
        cap["wave"] = cap["kepid"].map(lambda k: 1 if k in wave_ids else 2)
        parts.append(cap)
    sample = pd.concat(parts, ignore_index=True)
    return sample.sort_values(["wave", "split", "kepid"]).reset_index(drop=True)


def main():
    tce = pd.read_csv(LABELED_PATH)
    stars = assign_splits(star_table(tce))
    splits = tce.merge(stars[["kepid", "split"]], on="kepid", how="left")
    sample = sample_stars(stars)

    split_sets = {name: set(stars.loc[stars["split"] == name, "kepid"]) for name in ("train", "val", "test")}
    assert split_sets["train"].isdisjoint(split_sets["val"])
    assert split_sets["train"].isdisjoint(split_sets["test"])
    assert split_sets["val"].isdisjoint(split_sets["test"])
    assert splits["split"].notna().all()
    assert set(sample["has_planet"]) == {0, 1}
    assert (sample["wave"] == 1).sum() >= 30
    assert len(sample) <= SAMPLE_CAP

    splits.to_csv(SPLITS_PATH, index=False)
    sample.to_csv(SAMPLE_PATH, index=False)

    print(f"stars train/val/test = {len(split_sets['train'])}/{len(split_sets['val'])}/{len(split_sets['test'])}")
    print(f"tces  train/val/test = {(splits.split=='train').sum()}/{(splits.split=='val').sum()}/{(splits.split=='test').sum()}")
    print(f"sample stars={len(sample)} wave1={(sample.wave==1).sum()} planet_stars={int(sample.has_planet.sum())}")


if __name__ == "__main__":
    main()
