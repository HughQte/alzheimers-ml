# =================================================================
# --- SCRIPT 01: MRI DATA PREPROCESSING AND COHORT CONSTRUCTION ---
# =================================================================

# ==========================================
# 1. Define directories
# ==========================================

# Load libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Define project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Define raw and processed data directories
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed" 
# Create output directory if it does not exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Load the original FreeSurfer MRI dataset
# ==========================================

# Load the MRI dataset
def load_mri_data(filename):
    """Load the original FreeSurfer MRI dataset"""

    file_path = RAW_DIR / filename

    mri_raw = pd.read_csv(file_path, low_memory=False)

    print("MRI dataset loaded successfully")
    print(f"Rows: {mri_raw.shape[0]}")
    print(f"Columns: {mri_raw.shape[1]}")

    return mri_raw

# ==========================================
# 3. Initial inspection of the MRI dataset
# ==========================================
def inspect_mri_data(mri_raw):
    """Initial inspection of the MRI dataset."""

    print("\n--- MRI DATA INSPECTION ---")

    #==== Shape of the dataset ====
    print("\n--- RAW DATA SHAPE ---")
    print("Number of records:", mri_raw.shape[0])
    print("Number of columns:", mri_raw.shape[1])

    #==== Data types ====
    print("\n--- DATA TYPES ---")
    print(mri_raw.dtypes.value_counts())

    #==== Unique subjects ====
    print("\n--- UNIQUE SUBJECTS ---")
    print("Unique subjects:", mri_raw["PTID"].nunique())

    #==== Unique MRI images ====
    print("Unique MRI images:", mri_raw["IMAGEUID"].nunique())

    #==== Duplicated rows ====
    print("\n--- DUPLICATED CHECK ---")
    print("Duplicated rows:", mri_raw.duplicated().sum())
    print("Duplicated image IDs:", mri_raw["IMAGEUID"].duplicated().sum())

    #==== Magnetic field strength ====
    print("\n--- MAGNETIC FIELD STRENGTH ---")
    print(mri_raw["FIELD_STRENGTH"].value_counts(dropna=False))

    #==== Study phases ====
    print("\n--- STUDY PHASES ---")
    print(mri_raw["PHASE"].value_counts(dropna=False))

    #==== Visit codes ====
    print("\n--- VISIT CODES ---")
    print(mri_raw["VISCODE2"].value_counts(dropna=False))

    #==== Quality control ====
    print("\n--- OVERALL QUALITY CONTROL ---")
    print(mri_raw["OVERALLQC"].value_counts(dropna=False))

    #==== MRI examination dates ====
    print("\n--- EXAMINATION DATE RANGE ---")
    
    exam_dates = pd.to_datetime(
        mri_raw["EXAMDATE"], errors="coerce"
    )

    print("Earliest examination:", exam_dates.min())
    print("Latest examination:", exam_dates.max())

    #==== Missing values inspection ====
    print("\n--- MISSING VALUES ---")

    missing_summary = pd.DataFrame({
        "Missing_count": mri_raw.isna().sum(),
        "Missing_pct": mri_raw.isna().mean() * 100
    })

    missing_summary = missing_summary.sort_values(
        by="Missing_pct", ascending=False
    )

    print(missing_summary.round(2).to_string())

    #==== MRI feature inspection ====
    print("\n--- ORIGINAL MRI FEATURE ---")

    # Identify all MRI features
    mri_features = [
        col for col in mri_raw.columns
        if col.upper().startswith("ST")
        and col.upper().endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Total number of MRI features
    print("Total MRI features:", len(mri_features))

    # Distribution by feature category
    suffixes = ["SV", "CV", "SA", "TA", "TS"]

    for suffix in suffixes:
        features = [
            col for col in mri_features
            if col.upper().endswith(suffix)
        ]

        print(f"{suffix}: {len(features)}")

# ==========================================
# 4. Clean the dataset
# ==========================================
def clean_mri_data(mri_raw):
    """Clean the original FreeSurfer MRI dataset."""

    print("\n--- MRI DATA CLEANING ---")

    # Create a copy of the original dataset
    mri_clean = mri_raw.copy()

    # Standardize column names
    mri_clean.columns = (
        mri_clean.columns.str.strip().str.upper()
    )

    # Remove duplicate rows based on IMAGEUID
    mri_clean = mri_clean.drop_duplicates(subset="IMAGEUID")

    # Remove highly missing mri features columns (more than 90% missing values)
    mri_features = [
        col for col in mri_clean.columns
        if col.startswith("ST")
        and col.endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Calculate missing percentage for MRI features
    missing_pct = mri_clean[mri_features].isna().mean() * 100

    # Identify features with more than 90% missing values
    cols_to_drop = missing_pct[missing_pct > 90].index.tolist()

    # Remove highly missing features
    mri_clean = mri_clean.drop(columns=cols_to_drop)

    # Identify remaining MRI features
    mri_features = [
        col for col in mri_clean.columns
        if col.startswith("ST")
        and col.endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Record number of rows before removal
    rows_before = len(mri_clean)

    # Remove rows where all MRI features are missing
    mri_clean = mri_clean.dropna(
        subset=mri_features,
        how="all"
    )

    # Report cleaning results
    print("\n--- MISSING MRI RECORD REMOVAL ---")
    print("Original records:", rows_before)
    print("Removed records:", rows_before - len(mri_clean))
    print("Remaining records:", len(mri_clean))

    return mri_clean

# ==========================================
# 5. Select baseline MRI records
# ==========================================

def select_baseline_mri(mri_clean):
    """Select the earliest available MRI for each participant."""

    print("\n--- BASELINE MRI SELECTION ---")

    # Create a copy of the cleaned dataset
    mri_baseline = mri_clean.copy()

    # Convert examination dates
    mri_baseline["EXAMDATE"] = pd.to_datetime(
        mri_baseline["EXAMDATE"], errors="coerce"
    )

    # Remove records without valid subject IDs or examination dates
    mri_baseline = mri_baseline.dropna(
        subset=["PTID", "EXAMDATE"]
    )

    # Sort MRI records by participant and examination date
    mri_baseline = mri_baseline.sort_values(
        by=["PTID", "EXAMDATE", "IMAGEUID"]
    )

    # Select the earliest MRI record for each participant
    mri_baseline = mri_baseline.drop_duplicates(
        subset="PTID", keep="first"
    )

    # Reset index
    mri_baseline = mri_baseline.reset_index(drop=True)

    # Report baseline selection results
    print("Original MRI records:", len(mri_clean))
    print("Original unique subjects:", mri_clean["PTID"].nunique())
    print("Selected MRI records:", len(mri_baseline))
    print("Selected unique subjects:", mri_baseline["PTID"].nunique())
    print("Excluded records:", len(mri_clean) - len(mri_baseline))

    return mri_baseline

# ==========================================
# 6. Validate the final baseline MRI dataset
# ==========================================

def validate_final_mri_data(mri_baseline):
    """Validate the final baseline FreeSurfer MRI dataset."""

    print("\n--- FINAL BASELINE MRI DATA VALIDATION ---")

    # Identify remaining MRI features
    mri_features = [
        col for col in mri_baseline.columns
        if col.startswith("ST")
        and col.endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Dataset dimensions
    print("Number of records:", mri_baseline.shape[0])
    print("Number of columns:", mri_baseline.shape[1])
    print("Unique subjects:", mri_baseline["PTID"].nunique())
    print("Unique MRI images:", mri_baseline["IMAGEUID"].nunique())
    print("Remaining MRI features:", len(mri_features))

    # Check duplicated rows
    print("Duplicated rows:", mri_baseline.duplicated().sum())

    # Check highly missing MRI features
    missing_pct = mri_baseline[mri_features].isna().mean() * 100

    print("MRI features with >90% missingness:",
          (missing_pct > 90).sum())

    # Check records with no MRI measurements
    print("Records with all MRI features missing:",
          mri_baseline[mri_features].isna().all(axis=1).sum())

    # Check magnetic field strength
    print("\n--- MAGNETIC FIELD STRENGTH ---")
    print(mri_baseline["FIELD_STRENGTH"].value_counts(dropna=False))

    # Check quality control
    print("\n--- QUALITY CONTROL ---")
    print(mri_baseline["OVERALLQC"].value_counts(dropna=False))

    # Validate participant uniqueness
    assert mri_baseline["PTID"].is_unique, \
        "Duplicated participants detected"

    # Validate examination dates
    assert mri_baseline["EXAMDATE"].notna().all(), \
        "Missing examination dates detected"

    # Validate subject identifiers
    assert mri_baseline["PTID"].notna().all(), \
        "Missing participant identifiers detected"

    print("\n--- SELECTED VISIT CODE DISTRIBUTION ---")
    print(mri_baseline["VISCODE2"].value_counts(dropna=False))

# ==========================================
# ============ Execution block =============
# ==========================================
def main():
    # Load raw dataset
    mri_raw = load_mri_data("ucsf_fsx7.csv")

    # Inspect the raw dataseta
    inspect_mri_data(mri_raw)

    # Clean the dataset
    mri_clean = clean_mri_data(mri_raw)

    # Select baseline MRI cohort
    mri_baseline = select_baseline_mri(mri_clean)

    # Validate the final baseline dataset
    validate_final_mri_data(mri_baseline)

if __name__ == "__main__":
    main()
