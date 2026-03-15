import pandas as pd
import numpy as np

# scipy is optional — we fall back gracefully if not installed
try:
    from scipy.stats import skew as scipy_skew
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    Generates a detailed profile of any DataFrame.
    Returns a nested dict with per-column stats and a list of flagged issues.
    Also prints a formatted summary to the console.
    """
    profile = {
        "shape": {"rows": df.shape[0], "cols": df.shape[1]},
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": {},
        "issues": []
    }

    for col in df.columns:
        series = df[col]
        col_profile = {}

        col_profile["dtype"] = str(series.dtype)
        col_profile["null_count"] = int(series.isnull().sum())
        col_profile["null_pct"] = round(series.isnull().mean() * 100, 2)
        col_profile["unique_count"] = int(series.nunique())

        # Top 5 most frequent non-null values
        top5 = series.dropna().value_counts().head(5)
        col_profile["top_5_values"] = {str(k): int(v) for k, v in top5.items()}

        # --- Numeric columns ---
        if pd.api.types.is_numeric_dtype(series):
            col_profile["min"] = round(float(series.min()), 4) if not series.isna().all() else None
            col_profile["max"] = round(float(series.max()), 4) if not series.isna().all() else None
            col_profile["mean"] = round(float(series.mean()), 4) if not series.isna().all() else None
            col_profile["median"] = round(float(series.median()), 4) if not series.isna().all() else None
            col_profile["std"] = round(float(series.std()), 4) if not series.isna().all() else None

            if HAS_SCIPY and series.dropna().shape[0] > 2:
                col_profile["skewness"] = round(float(scipy_skew(series.dropna())), 4)
            else:
                # Manual skewness approximation (Pearson's second skewness coefficient)
                if col_profile["std"] and col_profile["std"] > 0:
                    col_profile["skewness"] = round(
                        3 * (col_profile["mean"] - col_profile["median"]) / col_profile["std"], 4
                    )
                else:
                    col_profile["skewness"] = None

            # Flag suspicious outliers (beyond 3 std from mean)
            if col_profile["mean"] is not None and col_profile["std"] is not None:
                mean, std = col_profile["mean"], col_profile["std"]
                outlier_count = int(((series < mean - 3 * std) | (series > mean + 3 * std)).sum())
                col_profile["outlier_count_3std"] = outlier_count
                if outlier_count > 0:
                    profile["issues"].append(
                        f"[{col}] {outlier_count} potential outlier(s) beyond 3 std from mean"
                    )

        # --- String/object columns ---
        elif series.dtype == object:
            lengths = series.dropna().str.len()
            if not lengths.empty:
                col_profile["avg_length"] = round(float(lengths.mean()), 2)
                col_profile["min_length"] = int(lengths.min())
                col_profile["max_length"] = int(lengths.max())
            else:
                col_profile["avg_length"] = None
                col_profile["min_length"] = None
                col_profile["max_length"] = None

            # Common patterns — rough check for emails, digits-only, dates
            sample = series.dropna()
            col_profile["has_emails"] = bool(sample.str.contains(r"@\w+\.\w+", regex=True).any())
            col_profile["has_numeric_strings"] = bool(sample.str.match(r"^\d+\.?\d*$").any())

            # High cardinality = too many unique values relative to total rows
            if series.nunique() > 0.9 * len(df) and len(df) > 20:
                profile["issues"].append(
                    f"[{col}] High cardinality — {series.nunique()} unique values out of {len(df)} rows"
                )

        # --- Single-value columns (useless features) ---
        if series.nunique(dropna=True) == 1:
            profile["issues"].append(
                f"[{col}] Single unique value — likely a constant column, useless for analysis"
            )

        # --- Mostly null ---
        if col_profile["null_pct"] == 100.0:
            profile["issues"].append(f"[{col}] 100% null — entire column is empty")
        elif col_profile["null_pct"] > 50:
            profile["issues"].append(
                f"[{col}] {col_profile['null_pct']}% missing — consider dropping or imputing carefully"
            )

        profile["columns"][col] = col_profile

    # --- Print formatted summary ---
    _print_summary(profile, df)

    return profile


def _print_summary(profile: dict, df: pd.DataFrame):
    print("=" * 65)
    print("DATA PROFILER REPORT")
    print("=" * 65)
    print(f"  Rows: {profile['shape']['rows']}  |  Cols: {profile['shape']['cols']}")
    print(f"  Memory: {profile['memory_bytes'] / 1024:.1f} KB")
    print(f"  Duplicate rows: {profile['duplicate_rows']}")

    print("\n" + "-" * 65)
    print(f"  {'Column':<20} {'Type':<12} {'Nulls':>6} {'Null%':>7} {'Unique':>8}")
    print("-" * 65)

    for col, stats in profile["columns"].items():
        print(
            f"  {col:<20} {stats['dtype']:<12} {stats['null_count']:>6} "
            f"{stats['null_pct']:>6.1f}% {stats['unique_count']:>8}"
        )

    print("\n--- Numeric Column Stats ---")
    for col, stats in profile["columns"].items():
        if "mean" in stats:
            print(f"  {col}: min={stats['min']}, max={stats['max']}, "
                  f"mean={stats['mean']}, median={stats['median']}, "
                  f"std={stats['std']}, skew={stats['skewness']}")

    print("\n--- String Column Stats ---")
    for col, stats in profile["columns"].items():
        if "avg_length" in stats and stats["avg_length"] is not None:
            print(f"  {col}: avg_len={stats['avg_length']}, "
                  f"min_len={stats['min_length']}, max_len={stats['max_length']}")

    if profile["issues"]:
        print("\n--- ⚠ Flagged Issues ---")
        for issue in profile["issues"]:
            print(f"  • {issue}")
    else:
        print("\n  No issues flagged.")

    print("=" * 65)


# -------------------------------------------------------
# Quick demo — run on the cleaned survey data if available
# -------------------------------------------------------

if __name__ == "__main__":
    try:
        df = pd.read_csv("cleaned_survey.csv")
        result = profile_dataframe(df)
        print(f"\nProfile dict has {len(result['columns'])} column entries.")
    except FileNotFoundError:
        # Fallback: create a small test DataFrame
        demo = pd.DataFrame({
            "id": range(1, 11),
            "score": [85, 90, 78, None, 92, 88, 76, 95, 200, 83],
            "label": ["A", "B", "A", "C", "B", "A", "A", "B", None, "C"],
            "constant": ["yes"] * 10
        })
        result = profile_dataframe(demo)
