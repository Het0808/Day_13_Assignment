import pandas as pd
import numpy as np
import json

# -------------------------------------------------------
# STEP 1: Create messy survey dataset (50+ rows, 8+ cols)
# Data quality issues baked in:
#   1. NaN / None values scattered around
#   2. Empty strings used as missing markers
#   3. Duplicate rows
#   4. Wrong dtypes (age as string, rating as string)
#   5. Inconsistent casing in text columns
#   6. Extra whitespace in names/cities
#   7. Invalid values: age = -5, 200; rating = 9
#   8. Hidden NaN markers: 'N/A', 'null', 'none', '-'
# -------------------------------------------------------

raw_data = {
    "respondent_id": list(range(1, 51)) + [22, 37],  # duplicates at end
    "name": [
        "  Arjun Sharma", "PRIYA NAIR", "rohan mehta", " Sneha Kapoor ",
        "AMIT VERMA", "divya iyer  ", "  Karan Singh", "POOJA REDDY",
        "rahul gupta", "  Anjali Joshi", "VIKRAM PATEL", "meera thomas ",
        "  Suresh Kumar", "KAVYA RAO", "abhishek das", " Riya Shah ",
        "DEEPAK MISHRA", "ananya bose  ", "  Rohit Jain", "SWATI TIWARI",
        "manish khanna", " Nisha Agarwal", "SANJAY DUBEY", "preethi nair ",
        "  Vishal Sharma", "GAURAV SINGH", "poornima rao", " Arun Kumar ",
        "KRISHNA IYER", "rashmi patel  ", "  Harish Menon", "SUNITA YADAV",
        "vivek sharma", " Pallavi Roy", "NITESH GUPTA", "leena mehta ",
        "  Sachin More", "BHAVNA JOSHI", "sunil verma", " Tanya Kapoor ",
        "GIRISH NAIR", "madhuri das  ", "  Ramesh Pillai", "SWAPNA REDDY",
        "ajay mishra", " Vidya Singh", "CHETAN PATEL", "jyoti thomas ",
        "  Mohan Rao", "KAVITHA KUMAR", "PRIYA NAIR", "ananya bose  "  # last 2 are dupes
    ],
    "age": [
        28, "thirty", 35, -5, 42, 29, 31, "N/A", 26, 38,
        45, 22, 200, 33, 27, 41, 36, "null", 29, 44,
        31, 25, 39, 28, 47, 34, 26, 43, 32, 37,
        48, 21, 30, 35, 28, 46, 33, 27, 41, 38,
        24, 36, 29, 43, 31, 25, 39, 28, 44, 32,
        "thirty", "null"  # dupes carry same issue
    ],
    "city": [
        "Mumbai", "  DELHI  ", "bangalore", "CHENNAI", "  Hyderabad",
        "Pune  ", "KOLKATA", "  Ahmedabad  ", "JAIPUR", "lucknow",
        "Mumbai", "SURAT", "  nagpur  ", "BHOPAL", "Indore",
        "  PATNA", "Vadodara  ", "COIMBATORE", "  Visakhapatnam", "kochi",
        "MYSURU", "  Agra  ", "NASHIK", "Rajkot", "  MEERUT",
        "Jabalpur  ", "N/A", "  AMRITSAR  ", "Guwahati", "ranchi",
        "SHIMLA", "  Jodhpur  ", "MADURAI", "Raipur", "  BAREILLY",
        "Aligarh  ", "MORADABAD", "  Saharanpur", "tiruppur", "GUNTUR",
        "  Warangal  ", "BHILAI", "Korba", "  DURGAPUR  ", "asansol",
        "BOKARO", "  Jamshedpur  ", "DHANBAD", "Cuttack", "BHUBANESWAR",
        "  DELHI  ", "COIMBATORE"
    ],
    "satisfaction_score": [
        4, 5, 3, "none", 4, 5, 2, 3, 4, "N/A",
        5, 3, 4, 2, 5, 3, 4, 5, "null", 2,
        4, 3, 5, 4, 2, 3, 4, 5, 3, 4,
        2, 5, 3, 4, 5, 2, 3, 4, 5, 3,
        4, 2, 5, 3, 4, 5, 2, 3, 4, 5,
        "none", "null"
    ],
    "rating": [
        "4.5", "3.8", "9",  # 9 is invalid (scale 1-5)
        "4.2", "2.1", "N/A", "3.7", "4.9", "3.3", "4.1",
        "5.0", "2.8", "4.4", "3.6", "4.7", "2.3", "3.9", "4.6", "3.1", "4.8",
        "2.5", "3.4", "4.3", "3.7", "4.1", "2.9", "3.8", "4.5", "3.2", "4.7",
        "2.6", "3.5", "4.2", "3.8", "4.6", "2.4", "3.7", "4.4", "3.0", "4.9",
        "2.7", "3.6", "4.3", "3.9", "4.5", "2.2", "3.8", "4.1", "3.3", "4.7",
        "N/A", "3.1"
    ],
    "product_used": [
        "  Mobile App  ", "WEB PORTAL", "mobile app", "  Web Portal  ",
        "DESKTOP", "desktop  ", "  Mobile App", "WEB PORTAL",
        "Mobile App", "  DESKTOP  ", "web portal", "Mobile App",
        "DESKTOP", "  mobile app  ", "Web Portal", "MOBILE APP",
        "desktop", "  WEB PORTAL  ", "Mobile App", "DESKTOP",
        "  web portal  ", "Mobile App", "WEB PORTAL", "desktop",
        "  MOBILE APP  ", "Web Portal", "DESKTOP", "  mobile app  ",
        "WEB PORTAL", "Desktop", "  Mobile App  ", "web portal",
        "DESKTOP", "Mobile App", "  WEB PORTAL  ", "desktop",
        "mobile app", "  DESKTOP  ", "Web Portal", "MOBILE APP",
        "  desktop  ", "Mobile App", "WEB PORTAL", "Desktop",
        "  mobile app  ", "Web Portal", "DESKTOP", "  MOBILE APP  ",
        "web portal", "Desktop", "WEB PORTAL", "DESKTOP"
    ],
    "feedback": [
        "Great product!", "  Could be better  ", None, "EXCELLENT SERVICE",
        "happy with it", "  Needs improvement  ", "Very satisfied!", "",
        "OK", "  Loved the experience  ", None, "Not bad",
        "  amazing!!  ", "GOOD", "pretty average", None,
        "  Satisfied  ", "VERY GOOD", "needs work", "  Excellent  ",
        "okay", None, "  GREAT  ", "fine", "  Not impressed  ",
        "good enough", None, "  HAPPY  ", "very nice", "average",
        "  SATISFIED  ", "good", None, "  loved it  ", "GREAT EXPERIENCE",
        "ok", "  nice  ", "WONDERFUL", None, "decent",
        "  POOR SERVICE  ", "bad", None, "  OUTSTANDING  ", "good",
        "  ok  ", None, "very good", "excellent", "  happy  ",
        "  Could be better  ", "DESKTOP"  # dupe rows
    ],
    "survey_date": [
        "15/03/2024", "2024-04-22", "10-May-2024", "2024-06-01",
        "25/07/2024", "2024-08-14", "05-Sep-2024", "2024-10-30",
        "12/11/2024", "2024-12-05", "18/01/2024", "2024-02-28",
        "07-Mar-2024", "2024-04-15", "20/05/2024", "2024-06-10",
        "30-Jul-2024", "2024-08-25", "14/09/2024", "2024-10-08",
        "22-Nov-2024", "2024-12-18", "09/01/2024", "2024-02-14",
        "28-Mar-2024", "2024-04-05", "16/05/2024", "2024-06-22",
        "04-Jul-2024", "2024-08-10", "19/09/2024", "2024-10-24",
        "06-Nov-2024", "2024-12-30", "13/01/2024", "2024-02-20",
        "08-Mar-2024", "2024-04-28", "17/05/2024", "2024-06-07",
        "26-Jul-2024", "2024-08-19", "03/09/2024", "2024-10-14",
        "21-Nov-2024", "2024-12-27", "11/01/2024", "2024-02-09",
        "24-Mar-2024", "2024-04-18", "2024-04-22", "2024-08-14"
    ]
}

df_raw = pd.DataFrame(raw_data)
df_raw.to_csv("survey_results.csv", index=False)
print(f"Raw dataset created: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")


# -------------------------------------------------------
# STEP 2: detect_issues() — returns data quality report
# -------------------------------------------------------

def detect_issues(df: pd.DataFrame) -> dict:
    hidden_markers = ["N/A", "null", "none", "None", "-", "n/a", ""]

    # Replace hidden markers with NaN for accurate counting
    df_check = df.replace(hidden_markers, np.nan)

    total_missing = df_check.isnull().sum().sum()
    missing_per_col = df_check.isnull().sum().to_dict()
    duplicate_count = df.duplicated().sum()

    # Check wrong types (columns that should be numeric but have strings)
    wrong_types = {}
    for col in ["age", "satisfaction_score", "rating"]:
        non_numeric = pd.to_numeric(df[col], errors="coerce").isna().sum() - df[col].isna().sum()
        if non_numeric > 0:
            wrong_types[col] = f"{non_numeric} non-numeric values"

    # Invalid value ranges
    invalid_values = {}
    age_col = pd.to_numeric(df["age"], errors="coerce")
    bad_ages = ((age_col < 0) | (age_col > 120)).sum()
    if bad_ages:
        invalid_values["age"] = f"{bad_ages} out-of-range values (< 0 or > 120)"

    rating_col = pd.to_numeric(df["rating"], errors="coerce")
    bad_ratings = ((rating_col < 1) | (rating_col > 5)).sum()
    if bad_ratings:
        invalid_values["rating"] = f"{bad_ratings} out-of-range values (outside 1-5)"

    return {
        "total_rows": len(df),
        "total_missing": int(total_missing),
        "missing_per_column": {k: int(v) for k, v in missing_per_col.items()},
        "duplicate_count": int(duplicate_count),
        "wrong_types": wrong_types,
        "invalid_values": invalid_values
    }


# -------------------------------------------------------
# STEP 3: clean_data() — the actual cleaning pipeline
# -------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Replace all hidden NaN markers first ---
    hidden_markers = ["N/A", "null", "none", "None", "-", "n/a"]
    df.replace(hidden_markers, np.nan, inplace=True)
    df.replace("", np.nan, inplace=True)  # empty strings = missing

    # --- Fix types ---
    # to_numeric with errors='coerce' is safer than astype() because it handles
    # mixed types (strings mixed with numbers) without crashing the whole script
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["satisfaction_score"] = pd.to_numeric(df["satisfaction_score"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    # --- Handle invalid values ---
    # Age: mark out-of-range values as NaN (can't fix -5 or 200, best to treat as missing)
    df.loc[(df["age"] < 0) | (df["age"] > 120), "age"] = np.nan
    # Rating: mark anything outside 1-5 as NaN (9.0 is clearly an input error)
    df.loc[(df["rating"] < 1) | (df["rating"] > 5), "rating"] = np.nan

    # --- Parse dates with mixed formats ---
    # dayfirst=True handles DD/MM/YYYY format common in Indian surveys
    df["survey_date"] = pd.to_datetime(df["survey_date"], dayfirst=True, errors="coerce")

    # --- Standardize text columns ---
    for col in ["name", "city", "product_used", "feedback"]:
        df[col] = df[col].str.strip()
        df[col] = df[col].str.lower()
        # Collapse multiple spaces into one (handles "  New  York  " type issues)
        df[col] = df[col].str.replace(r"\s+", " ", regex=True)

    # --- Fill missing values ---
    # age: median is safer than mean here because age distributions can be skewed
    # and a few invalid values (like 200) would pull the mean up significantly
    df["age"] = df["age"].fillna(df["age"].median())

    # satisfaction_score: use mode (most common score) since it's a discrete 1-5 scale,
    # mean would give a float like 3.6 which isn't a valid survey response
    df["satisfaction_score"] = df["satisfaction_score"].fillna(df["satisfaction_score"].mode()[0])

    # rating: use median since it's slightly skewed; better than mean for ordinal-ish data
    df["rating"] = df["rating"].fillna(df["rating"].median())

    # city: fill with 'unknown' — can't infer city from other columns
    df["city"] = df["city"].fillna("unknown")

    # feedback: fill with 'no feedback' — NaN in open text just means they skipped it
    df["feedback"] = df["feedback"].fillna("no feedback")

    # --- Drop unfixable rows ---
    # Rows where the core ID or date is missing can't be reliably used
    df.dropna(subset=["respondent_id", "survey_date"], inplace=True)

    # --- Remove duplicates ---
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


# -------------------------------------------------------
# STEP 4: Before/After comparison
# -------------------------------------------------------

def compare_before_after(df_before: pd.DataFrame, df_after: pd.DataFrame):
    print("\n" + "=" * 60)
    print("BEFORE vs AFTER CLEANING")
    print("=" * 60)

    print(f"\n{'Metric':<30} {'Before':>10} {'After':>10}")
    print("-" * 50)
    print(f"{'Rows':<30} {df_before.shape[0]:>10} {df_after.shape[0]:>10}")
    print(f"{'Total nulls':<30} {df_before.isnull().sum().sum():>10} {df_after.isnull().sum().sum():>10}")
    print(f"{'Duplicates':<30} {df_before.duplicated().sum():>10} {df_after.duplicated().sum():>10}")

    mem_before = df_before.memory_usage(deep=True).sum() / 1024
    mem_after = df_after.memory_usage(deep=True).sum() / 1024
    print(f"{'Memory (KB)':<30} {mem_before:>10.1f} {mem_after:>10.1f}")

    print(f"\n{'Column':<22} {'Before dtype':>14} {'After dtype':>14} {'Nulls before':>14} {'Nulls after':>13}")
    print("-" * 80)
    for col in df_before.columns:
        nb = df_before[col].isnull().sum()
        na = df_after[col].isnull().sum() if col in df_after.columns else "-"
        print(f"{col:<22} {str(df_before[col].dtype):>14} {str(df_after[col].dtype):>14} {nb:>14} {str(na):>13}")


# -------------------------------------------------------
# STEP 5: Run everything
# -------------------------------------------------------

print("\n--- ISSUE DETECTION REPORT ---")
report = detect_issues(df_raw)
for key, val in report.items():
    print(f"  {key}: {val}")

df_clean = clean_data(df_raw)

compare_before_after(df_raw, df_clean)

# Export
df_clean.to_csv("cleaned_survey.csv", index=False)
print("\n✓ Exported: cleaned_survey.csv")

with open("data_quality_report.json", "w") as f:
    json.dump(report, f, indent=2)
print("✓ Exported: data_quality_report.json")
