"""Shared constants, data loading, labelling and splitting for the CENG463 take-home.

Every notebook imports from here so that all questions use the same data,
the same labels and the same train/validation/test partition.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "players_22.csv"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
SPLIT_PATH = ROOT / "results" / "splits.csv"

# ---------------------------------------------------------------------------
# Target: position group derived from the PRIMARY (first listed) position
# ---------------------------------------------------------------------------
POSITION_GROUP = {
    "GK": "GK",
    "CB": "DEF", "LB": "DEF", "RB": "DEF", "LWB": "DEF", "RWB": "DEF",
    "CDM": "MID", "CM": "MID", "CAM": "MID", "LM": "MID", "RM": "MID",
    "ST": "FWD", "CF": "FWD", "LW": "FWD", "RW": "FWD",
}
GROUP_ORDER = ["GK", "DEF", "MID", "FWD"]

# ---------------------------------------------------------------------------
# Dropped columns, grouped by the reason reported in Section 2 of the report
# ---------------------------------------------------------------------------
DROP_IDENTIFIERS = [  # no predictive meaning / unique per row
    "sofifa_id", "player_url", "short_name", "long_name", "dob",
    "player_face_url", "club_logo_url", "club_flag_url",
    "nation_logo_url", "nation_flag_url",
    "club_team_id", "nationality_id", "club_joined",
]
DROP_POSITION_LEAKAGE = [  # encode the target (position) directly or by convention
    "player_positions", "club_position", "nation_position",
    "club_jersey_number", "nation_jersey_number",
    "ls", "st", "rs", "lw", "lf", "cf", "rf", "rw", "lam", "cam", "ram",
    "lm", "lcm", "cm", "rcm", "rm", "lwb", "ldm", "cdm", "rdm", "rwb",
    "lb", "lcb", "cb", "rcb", "rb", "gk",
]
DROP_SPARSE = [  # >= 85% missing
    "nation_team_id", "club_loaned_from", "player_tags", "goalkeeping_speed",
]
DROP_TAGS = [  # in-game behaviour tags, missing for about half of the players
    "player_traits",
]
DROP_VALUE_LEAKAGE = [  # Q3 only: derived from the same valuation as value_eur
    "release_clause_eur", "wage_eur",
]

DROP_HIGH_CARDINALITY = [  # many categories, no clear relation to either target
    "club_name", "nationality_name",
]

# ---------------------------------------------------------------------------
# Feature sets actually used
# ---------------------------------------------------------------------------
SKILL_COLS = [  # 34 individual 0-99 ratings (goalkeeping_speed excluded: sparse)
    "attacking_crossing", "attacking_finishing", "attacking_heading_accuracy",
    "attacking_short_passing", "attacking_volleys",
    "skill_dribbling", "skill_curve", "skill_fk_accuracy", "skill_long_passing",
    "skill_ball_control",
    "movement_acceleration", "movement_sprint_speed", "movement_agility",
    "movement_reactions", "movement_balance",
    "power_shot_power", "power_jumping", "power_stamina", "power_strength",
    "power_long_shots",
    "mentality_aggression", "mentality_interceptions", "mentality_positioning",
    "mentality_vision", "mentality_penalties", "mentality_composure",
    "defending_marking_awareness", "defending_standing_tackle",
    "defending_sliding_tackle",
    "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
    "goalkeeping_positioning", "goalkeeping_reflexes",
]
SUMMARY_COLS = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]  # NaN for all GKs
PROFILE_NUM = ["height_cm", "weight_kg", "age", "weak_foot", "skill_moves"]
PROFILE_CAT = ["preferred_foot", "work_rate", "body_type"]

CLS_NUM = SKILL_COLS + SUMMARY_COLS + PROFILE_NUM
CLS_CAT = PROFILE_CAT

# Q3 adds rating/reputation/league information; position_group is added as a
# legitimate input there (position is known when valuing a player).
REG_EXTRA_NUM = ["overall", "potential", "international_reputation",
                 "league_level", "club_contract_valid_until"]
REG_EXTRA_CAT = ["real_face", "league_name", "position_group"]
REG_NUM = CLS_NUM + REG_EXTRA_NUM
REG_CAT = CLS_CAT + REG_EXTRA_CAT
REG_TARGET = "value_eur"

# Excluded from classification only (used in Q3):
#   overall, potential  -> EA computes overall for the player's own position
#   international_reputation, real_face, value_eur -> economic/fame, not position
#   league_name, league_level, club_contract_valid_until -> no relation to position


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, low_memory=False)


def primary_positions(df: pd.DataFrame) -> pd.Series:
    return df["player_positions"].str.split(",").str[0].str.strip()


def position_group(df: pd.DataFrame) -> pd.Series:
    return primary_positions(df).map(POSITION_GROUP).rename("position_group")


def is_multi_group(df: pd.DataFrame) -> pd.Series:
    """True if the player's listed positions span more than one group.
    Used ONLY for evaluation/error analysis, never as a feature."""
    groups = df["player_positions"].str.split(",").apply(
        lambda ps: {POSITION_GROUP[p.strip()] for p in ps})
    return (groups.str.len() > 1).rename("multi_group")


def make_splits(y: pd.Series, seed: int = SEED) -> pd.Series:
    """Stratified 60/20/20 split. Returns a Series of 'train'/'val'/'test'
    aligned with y's index. Stage 1 separates 60% train from 40% hold-out;
    stage 2 splits the hold-out 50/50 into validation and test."""
    idx = y.index
    tr, hold = train_test_split(idx, test_size=0.40, stratify=y, random_state=seed)
    va, te = train_test_split(hold, test_size=0.50, stratify=y.loc[hold], random_state=seed)
    split = pd.Series("train", index=idx, name="split")
    split.loc[va] = "val"
    split.loc[te] = "test"
    return split


def load_splits() -> pd.Series:
    """Read the frozen split written by the Q1 notebook."""
    return pd.read_csv(SPLIT_PATH, index_col=0)["split"]


def load_classification():
    """Return (X, y, split) for the classification task, using the frozen split."""
    df = load_raw()
    y = position_group(df)
    X = df[CLS_NUM + CLS_CAT]
    split = load_splits()
    return X, y, split


def make_preprocessor(family: str, num_cols=None, cat_cols=None, use_cats: bool = True):
    """Leakage-safe preprocessing, always fitted inside a Pipeline on training data only.

    family
        "scaled" : median imputation + standardisation (Logistic Regression, k-NN)
        "tree"   : median imputation only (trees and tree ensembles are scale-invariant)
        "nb"     : median imputation only (GaussianNB estimates a per-class mean and
                   variance for each feature, so scaling does not change it)
    Categorical columns are one-hot encoded; categories unseen in training are
    encoded as all zeros instead of raising an error.
    """
    num_cols = list(CLS_NUM if num_cols is None else num_cols)
    cat_cols = list(CLS_CAT if cat_cols is None else cat_cols)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if family == "scaled":
        num_steps.append(("scale", StandardScaler()))
    elif family not in ("tree", "nb"):
        raise ValueError(f"unknown family: {family}")
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if use_cats and cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(transformers)


def oversample_classes(X: pd.DataFrame, y: pd.Series, seed: int = SEED):
    """Random oversampling of every class to the size of the largest class.
    Call it on training data only, never before a split."""
    from sklearn.utils import resample
    n_max = y.value_counts().max()
    parts = [resample(X[y == c], y[y == c], replace=True, n_samples=n_max, random_state=seed)
             for c in sorted(y.unique())]
    return pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])


def load_regression():
    """Return (X, y, split) for the Q3 regression task (target: value_eur).
    Uses the same frozen split as the classification task; rows with a missing
    target are removed."""
    df = load_raw()
    df["position_group"] = position_group(df)
    keep = df[REG_TARGET].notna()
    X = df.loc[keep, REG_NUM + REG_CAT]
    y = df.loc[keep, REG_TARGET]
    split = load_splits().loc[keep]
    return X, y, split
