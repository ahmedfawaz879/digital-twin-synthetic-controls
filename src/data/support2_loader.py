# ============================================================
# SUPPORT2: REAL DATA LOADER + LEAKAGE-FREE REFERENCE/HOLDOUT
# ============================================================

from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd

from src.utils.config import Config


# ------------------------------------------------------------
# 1. Kaggle SUPPORT2 location
# ------------------------------------------------------------

SUPPORT2_KAGGLE_DIR = Path(
    "/kaggle/input/datasets/margaritakholostova/"
    "support-ii-dataset-with-critically-ill-patients"
)


# ------------------------------------------------------------
# 2. Required SUPPORT2 clinical variables
# ------------------------------------------------------------

SUPPORT2_FEATURES = [
    "age",
    "sex",
    "num.co",
    "meanbp",
    "hrt",
    "resp",
    "temp",
    "wblc",
    "sod",
    "crea",
    "alb",
    "bili",
    "bun",
    "glucose",
]


# ------------------------------------------------------------
# 3. Robust column normalization
# ------------------------------------------------------------

def _normalize_column_name(c: str) -> str:
    c = str(c).strip()
    c = c.replace("﻿", "")
    return c


def _find_column(df: pd.DataFrame, candidates):
    """
    Return the first matching column from candidates.

    Matching is case-insensitive and also tolerates spaces,
    underscores, periods and hyphens.
    """
    normalized = {}

    for c in df.columns:
        key = (
            str(c)
            .strip()
            .lower()
            .replace(" ", "")
            .replace("_", "")
            .replace("-", "")
            .replace(".", "")
        )
        normalized[key] = c

    for candidate in candidates:
        key = (
            str(candidate)
            .strip()
            .lower()
            .replace(" ", "")
            .replace("_", "")
            .replace("-", "")
            .replace(".", "")
        )
        if key in normalized:
            return normalized[key]

    return None


# ------------------------------------------------------------
# 4. Locate the real CSV
# ------------------------------------------------------------

def _find_support2_csv(root: Path) -> Path:
    if not root.exists():
        raise FileNotFoundError(
            f"SUPPORT2 Kaggle directory does not exist:\n{root}"
        )

    csv_candidates = sorted(root.rglob("*.csv"))

    if not csv_candidates:
        raise FileNotFoundError(
            f"No CSV files found recursively under:\n{root}"
        )

    print("[SUPPORT2] CSV candidates found:")
    for p in csv_candidates:
        print(f"    {p}")

    # Prefer filenames that look like SUPPORT2 data.
    preferred = [
        p for p in csv_candidates
        if "support" in p.name.lower()
        or "support" in str(p.parent).lower()
    ]

    return preferred[0] if preferred else csv_candidates[0]


# ------------------------------------------------------------
# 5. Load and standardize real SUPPORT2
# ------------------------------------------------------------

def load_support2_kaggle(root: Path) -> pd.DataFrame:

    csv_path = _find_support2_csv(root)

    print(f"\n[SUPPORT2] Loading real data from:")
    print(f"    {csv_path}")

    df = pd.read_csv(csv_path)

    df.columns = [_normalize_column_name(c) for c in df.columns]

    print(f"[SUPPORT2] Raw shape: {df.shape}")
    print("[SUPPORT2] Raw columns:")
    print(list(df.columns))

    # --------------------------------------------------------
    # Identify survival outcome columns
    # --------------------------------------------------------

    event_col = _find_column(
        df,
        [
            "death",
            "event",
            "mortality",
            "dead",
        ],
    )

    duration_col = _find_column(
        df,
        [
            "d.time",
            "d_time",
            "dtime",
            "duration",
            "survival",
            "survtime",
            "time",
            "death_time",
        ],
    )

    dnr_col = _find_column(
        df,
        [
            "dnr",
            "dnr status",
            "dnr_status",
            "dnrstatus",
        ],
    )

    if event_col is None:
        raise KeyError(
            "[SUPPORT2] Could not identify the death/event column.\n"
            f"Available columns: {list(df.columns)}"
        )

    if duration_col is None:
        raise KeyError(
            "[SUPPORT2] Could not identify the survival-duration column.\n"
            f"Available columns: {list(df.columns)}"
        )

    if dnr_col is None:
        raise KeyError(
            "[SUPPORT2] Could not identify the DNR column.\n"
            f"Available columns: {list(df.columns)}"
        )

    print("\n[SUPPORT2] Detected outcome columns:")
    print(f"    event/death : {event_col}")
    print(f"    duration    : {duration_col}")
    print(f"    DNR         : {dnr_col}")

    # --------------------------------------------------------
    # Rename to the notebook's canonical schema
    # --------------------------------------------------------

    rename_map = {
        event_col: "event",
        duration_col: "duration",
        dnr_col: "dnr",
    }

    df = df.rename(columns=rename_map)

    # --------------------------------------------------------
    # Stable patient identifier
    #
    # IMPORTANT:
    # Do this BEFORE any filtering/resetting so that the
    # reference/holdout split can be checked using actual
    # patient identity rather than regenerated row numbers.
    # --------------------------------------------------------

    patient_col = _find_column(
        df,
        [
            "id",
            "patient_id",
            "patientid",
            "record_id",
            "recordid",
        ],
    )

    if patient_col is not None and patient_col != "patient_id":
        df = df.rename(columns={patient_col: "patient_id"})

    if "patient_id" not in df.columns:
        df["patient_id"] = np.arange(len(df), dtype=np.int64)

    # Make absolutely sure patient IDs are unique.
    if df["patient_id"].duplicated().any():
        print(
            "[SUPPORT2][WARN] Existing patient ID is not unique; "
            "creating a unique source-row patient identifier."
        )
        df["patient_id"] = np.arange(len(df), dtype=np.int64)

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    df["event"] = pd.to_numeric(df["event"], errors="coerce")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")

    # --------------------------------------------------------
    # Remove rows without usable survival outcome / DNR
    # --------------------------------------------------------

    before = len(df)

    df = df.dropna(
        subset=["event", "duration", "dnr"]
    ).copy()

    print(
        f"[SUPPORT2] Removed {before - len(df):,} rows "
        "with missing event/duration/DNR."
    )

    # --------------------------------------------------------
    # Standardize event
    #
    # SUPPORT2 death is expected to be 0/1. Keep this defensive
    # conversion so strings such as "yes"/"no" also work.
    # --------------------------------------------------------

    if not pd.api.types.is_numeric_dtype(df["event"]):
        event_map = {
            "yes": 1,
            "y": 1,
            "true": 1,
            "dead": 1,
            "death": 1,
            "1": 1,
            "no": 0,
            "n": 0,
            "false": 0,
            "alive": 0,
            "0": 0,
        }

        df["event"] = (
            df["event"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(event_map)
        )

    df["event"] = pd.to_numeric(
        df["event"], errors="coerce"
    )

    df = df.dropna(subset=["event"]).copy()
    df["event"] = (df["event"] > 0).astype(float)

    # --------------------------------------------------------
    # Duration must be positive
    # --------------------------------------------------------

    df["duration"] = pd.to_numeric(
        df["duration"], errors="coerce"
    )

    df = df[
        np.isfinite(df["duration"])
        & (df["duration"] > 0)
    ].copy()

    # Keep the notebook's native follow-up scale.
    df["duration"] = df["duration"].clip(lower=1)

    # --------------------------------------------------------
    # Define the two REAL clinical arms
    #
    # "no dnr" -> full_code
    # anything else indicating a DNR order -> dnr
    # --------------------------------------------------------

    dnr_str = (
        df["dnr"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["arm"] = np.where(
        dnr_str.isin([
            "no dnr",
            "no_dnr",
            "nodnr",
            "no",
            "none",
            "0",
        ]),
        "full_code",
        "dnr",
    )

    # --------------------------------------------------------
    # Check required clinical variables
    # --------------------------------------------------------

    missing_features = [
        c for c in SUPPORT2_FEATURES
        if c not in df.columns
    ]

    if missing_features:
        print(
            "\n[SUPPORT2][WARN] Some expected clinical "
            "features are missing:"
        )
        print(missing_features)
        print(
            "\nAvailable columns are:"
        )
        print(list(df.columns))

    # --------------------------------------------------------
    # Final deterministic ordering
    # --------------------------------------------------------

    df = df.sort_values(
        "patient_id"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    assert "event" in df.columns
    assert "duration" in df.columns
    assert "dnr" in df.columns
    assert "arm" in df.columns
    assert "patient_id" in df.columns

    assert df["patient_id"].is_unique
    assert (df["duration"] > 0).all()
    assert set(df["arm"].unique()).issubset(
        {"full_code", "dnr"}
    )

    print("\n[SUPPORT2] REAL DATA LOADED")
    print(f"[SUPPORT2] Final shape: {df.shape}")
    print(
        f"[SUPPORT2] Unique patients: "
        f"{df['patient_id'].nunique():,}"
    )
    print(
        f"[SUPPORT2] Overall event rate: "
        f"{df['event'].mean():.3f}"
    )
    print("\n[SUPPORT2] Arm counts:")
    print(df["arm"].value_counts())

    return df


# ------------------------------------------------------------
# 5b. UCI fetch path (documented in the Data Access Note as the
# primary, no-credentialing loading method) -- NOT IMPLEMENTED.
#
# NOTE (repo-ingest): the source notebook's Sec. 2 ("Data Access
# Note") states that fetch_ucirepo(id=880) is the primary loading
# path, with the Kaggle directory above only as a fallback for
# sessions with internet disabled. However, the notebook's actual
# executed code never calls fetch_ucirepo anywhere -- only
# load_support2_kaggle() (above) is used, unconditionally, and it
# raises if the Kaggle directory is unavailable. This stub exists
# so the module's shape matches what Sec. 2 documents; it is not
# a working implementation and was not present in the notebook.
# ------------------------------------------------------------

def fetch_support2_ucirepo(uci_id: int = 880) -> pd.DataFrame:
    """Fetch SUPPORT2 directly from the UCI ML Repository (no
    credentialing, no Kaggle attachment required).

    NOT IMPLEMENTED: the source notebook documents this as the
    primary data-access path (see src/data/README_DATA_ACCESS.md)
    but never actually calls `ucimlrepo.fetch_ucirepo` or maps its
    output onto the canonical schema used by `load_support2_kaggle`
    (patient_id/event/duration/dnr/arm + SUPPORT2_FEATURES). Wire
    this up before relying on the documented no-credentialing path.
    """
    raise NotImplementedError(
        "fetch_support2_ucirepo is a scaffolding stub: the source "
        "notebook documents fetch_ucirepo(id=880) as the primary "
        "data-access path but never implements or calls it. See "
        "the repo-ingest note above load_support2_kaggle()."
    )


# ------------------------------------------------------------
# 6. Synthetic generator retained ONLY as an explicit fallback
# ------------------------------------------------------------

def make_synthetic_support2(
    n: int,
    cfg: Config,
    seed: int,
) -> pd.DataFrame:
    """Synthetic SUPPORT2-like data.

    This is retained for debugging only. Real SUPPORT2 should
    be used for the actual experiment.
    """
    rng = np.random.RandomState(seed)

    age = rng.normal(65, 15, n).clip(18, 100)
    severity = rng.normal(0, 1, n)

    linear_pred = (
        0.03 * (age - 65)
        + 0.8 * severity
    )

    duration = rng.exponential(
        scale=np.exp(-linear_pred) * 100
    ).clip(
        1,
        cfg.max_followup_days * 2,
    )

    censor_time = rng.exponential(
        scale=150,
        size=n,
    )

    event = (
        duration <= censor_time
    ).astype(float)

    duration = np.minimum(
        duration,
        censor_time,
    )

    dnr_prob = 1 / (
        1 + np.exp(-(severity - 0.3))
    )

    arm = np.where(
        rng.rand(n) < dnr_prob,
        "dnr",
        "full_code",
    )

    df = pd.DataFrame({
        "patient_id": np.arange(n),
        "age": age,
        "sex": rng.choice([1, 2], n),
        "num.co": rng.poisson(1.5, n),
        "meanbp": rng.normal(80, 15, n),
        "hrt": rng.normal(90, 20, n),
        "resp": rng.normal(20, 6, n),
        "temp": rng.normal(37, 0.8, n),
        "wblc": rng.normal(11, 5, n),
        "sod": rng.normal(137, 5, n),
        "crea": rng.normal(1.5, 1.0, n).clip(0.3),
        "alb": rng.normal(3.0, 0.6, n),
        "bili": rng.normal(1.2, 1.5, n).clip(0.1),
        "bun": rng.normal(30, 20, n).clip(2),
        "glucose": rng.normal(140, 60, n).clip(40),
        "event": event,
        "duration": duration,
        "arm": arm,
    })

    return df
