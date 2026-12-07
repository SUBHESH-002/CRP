"""Dataset ingestion, class-weight computation, stratified splitting, and preprocessing.

Implements the exact data pipeline described in Hartomo et al. (IEEE Access 2025):
- Statlog German Credit (UCI / OpenML `credit-g`): 1,000 rows, 13 categorical + 7 numerical,
  binary target (Class 0 = Bad Credit [300], Class 1 = Good Credit [700]).
- BISAID MSME dataset: 2,563 rows, 3 categorical + 4 numerical, 4-class target
  (Class 0: 379, Class 1: 1146, Class 2: 539, Class 3: 499), with a schema-compatible
  deterministic synthetic fallback when the proprietary Bank Indonesia CSV is not present.
- Full-dataset inverse-frequency class weights computed BEFORE splitting via Eq. (1):
  w_i = N / N_i.
- Strict 80:10:10 stratified train/val/test split (seed=42).
- Fit-on-train-only imputation, OrdinalEncoder for categorical embeddings, and
  MinMaxScaler(feature_range=(-1, 1)) for numerical features to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer, TargetEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Canonical German Credit column mapping from OpenML `credit-g` to paper names
GERMAN_OPENML_TO_PAPER: Dict[str, str] = {
    "own_telephone": "Telephone",
    "foreign_worker": "Foreign worker",
    "other_parties": "Guarantors",
    "other_payment_plans": "Other installment plans",
    "housing": "Housing",
    "checking_status": "Status of existing checking",
    "property_magnitude": "Property",
    "job": "Job",
    "credit_history": "Credit history",
    "savings_status": "Savings account",
    "employment": "Present employment since",
    "personal_status": "Personal status and sex",
    "purpose": "Purpose",
    "duration": "Duration (months)",
    "credit_amount": "Credit amount",
    "installment_commitment": "Installment rate",
    "residence_since": "Present residence since",
    "age": "Age (years)",
    "existing_credits": "Number of existing credits",
    "num_dependents": "Number of liable people",
}

GERMAN_CAT_COLS: List[str] = [
    "Telephone",
    "Foreign worker",
    "Guarantors",
    "Other installment plans",
    "Housing",
    "Status of existing checking",
    "Property",
    "Job",
    "Credit history",
    "Savings account",
    "Present employment since",
    "Personal status and sex",
    "Purpose",
]

GERMAN_NUM_COLS: List[str] = [
    "Duration (months)",
    "Credit amount",
    "Installment rate",
    "Present residence since",
    "Age (years)",
    "Number of existing credits",
    "Number of liable people",
]

GERMAN_CLASS_NAMES: List[str] = ["Bad Credit (0)", "Good Credit (1)"]

BISAID_CAT_COLS: List[str] = ["City", "Province", "Sector"]
BISAID_NUM_COLS: List[str] = [
    "Labour",
    "Total Assets",
    "Annual Sales",
    "Financing Needs",
]
BISAID_CLASS_NAMES: List[str] = [
    "Class 0 (High Risk)",
    "Class 1 (Low Risk)",
    "Class 2 (Moderate Risk)",
    "Class 3 (Elevated Risk)",
]

BISAID_RAW_COL_ALIASES: Dict[str, str] = {
    "CITY": "City",
    "KOTA": "City",
    "KABUPATEN": "City",
    "PROVINCE": "Province",
    "PROVINSI": "Province",
    "SECTOR": "Sector",
    "SEKTOR": "Sector",
    "LABOUR": "Labour",
    "LABOR": "Labour",
    "TENAGA_KERJA": "Labour",
    "TOTAL_ASSETS": "Total Assets",
    "TOTAL_ASET": "Total Assets",
    "ANNUAL_SALES": "Annual Sales",
    "PENJUALAN_TAHUN": "Annual Sales",
    "PENJUALAN_TAHUNAN": "Annual Sales",
    "FINANCING_NEEDS": "Financing Needs",
    "KEBUTUHAN_PEMBIAYAAN": "Financing Needs",
    "TARGET": "class",
    "LABEL": "class",
    "STATUS": "class",
    "CLASS": "class",
}


@dataclass
class DatasetMetadata:
    """Dataset-level schema and class weight metadata."""

    name: str
    cat_cols: List[str]
    num_cols: List[str]
    class_names: List[str]
    num_classes: int
    class_weights: np.ndarray
    class_counts: np.ndarray
    is_synthetic: bool = False


@dataclass
class PreparedSplit:
    """Preprocessed train/val/test tensors and fitted transformers (fit on train only)."""

    metadata: DatasetMetadata
    cat_cardinalities: List[int]
    X_train_cat: np.ndarray
    X_train_num: np.ndarray
    y_train: np.ndarray
    X_val_cat: np.ndarray
    X_val_num: np.ndarray
    y_val: np.ndarray
    X_test_cat: np.ndarray
    X_test_num: np.ndarray
    y_test: np.ndarray
    raw_train_df: pd.DataFrame
    raw_val_df: pd.DataFrame
    raw_test_df: pd.DataFrame
    cat_imputer: SimpleImputer
    num_imputer: SimpleImputer
    cat_encoder: OrdinalEncoder
    num_scaler: MinMaxScaler
    # Upgraded leakage-free engineered & transformed views (fit strictly on train)
    eng_cat_cols: List[str] = None  # type: ignore[assignment]
    eng_num_cols: List[str] = None  # type: ignore[assignment]
    eng_cat_cardinalities: List[int] = None  # type: ignore[assignment]
    X_train_eng_cat: np.ndarray = None  # type: ignore[assignment]
    X_train_eng_num: np.ndarray = None  # type: ignore[assignment]
    X_val_eng_cat: np.ndarray = None  # type: ignore[assignment]
    X_val_eng_num: np.ndarray = None  # type: ignore[assignment]
    X_test_eng_cat: np.ndarray = None  # type: ignore[assignment]
    X_test_eng_num: np.ndarray = None  # type: ignore[assignment]
    X_train_hybrid: np.ndarray = None  # type: ignore[assignment]
    X_val_hybrid: np.ndarray = None  # type: ignore[assignment]
    X_test_hybrid: np.ndarray = None  # type: ignore[assignment]
    eng_cat_imputer: Optional[SimpleImputer] = None
    eng_num_imputer: Optional[SimpleImputer] = None
    eng_cat_encoder: Optional[OrdinalEncoder] = None
    eng_power_scaler: Optional[PowerTransformer] = None
    eng_ohe: Optional[OneHotEncoder] = None
    eng_target_encoder: Optional[TargetEncoder] = None

    @property
    def feature_names(self) -> List[str]:
        return self.metadata.cat_cols + self.metadata.num_cols

    @property
    def eng_feature_names(self) -> List[str]:
        return (self.eng_cat_cols or []) + (self.eng_num_cols or [])

    def transform_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Transform a raw DataFrame using the fitted train-only preprocessors."""
        cat_df = df[self.metadata.cat_cols].astype(str)
        num_df = df[self.metadata.num_cols].astype(float)

        cat_imp = self.cat_imputer.transform(cat_df)
        cat_enc = self.cat_encoder.transform(cat_imp).astype(np.int64)
        # Map any unknown sentinel (-1) to the reserved last index (cardinality - 1)
        for j, card in enumerate(self.cat_cardinalities):
            unknown_idx = card - 1
            cat_enc[:, j] = np.where(cat_enc[:, j] < 0, unknown_idx, cat_enc[:, j])
            cat_enc[:, j] = np.clip(cat_enc[:, j], 0, unknown_idx)

        num_imp = self.num_imputer.transform(num_df)
        num_scaled = self.num_scaler.transform(num_imp).astype(np.float32)
        return cat_enc, num_scaled

    def transform_engineered_df(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform raw DataFrame into (eng_cat, eng_num, hybrid_features) using train-fit preprocessors."""
        eng_df, eng_cat_cols, eng_num_cols = engineer_domain_features(df, self.metadata.name)
        cat_imp = self.eng_cat_imputer.transform(eng_df[eng_cat_cols].astype(str))
        cat_enc = self.eng_cat_encoder.transform(cat_imp).astype(np.int64)
        for j, card in enumerate(self.eng_cat_cardinalities):
            unk_idx = card - 1
            cat_enc[:, j] = np.where(cat_enc[:, j] < 0, unk_idx, cat_enc[:, j])
            cat_enc[:, j] = np.clip(cat_enc[:, j], 0, unk_idx)

        num_imp = self.eng_num_imputer.transform(eng_df[eng_num_cols].astype(float))
        num_scaled = self.eng_power_scaler.transform(num_imp).astype(np.float32)

        ohe_feat = self.eng_ohe.transform(cat_imp)
        te_feat = self.eng_target_encoder.transform(
            pd.DataFrame(cat_imp, columns=eng_cat_cols)
        )
        hybrid_feat = np.hstack([ohe_feat, te_feat, num_scaled]).astype(np.float32)
        return cat_enc, num_scaled, hybrid_feat


def compute_paper_class_weights(y: np.ndarray, num_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Equation (1) inverse-frequency class weights: w_i = N / N_i.

    Args:
        y: Full-dataset integer labels prior to splitting.
        num_classes: Total number of target classes.

    Returns:
        Tuple of (class_weights float32 array, class_counts int64 array).
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.int64)
    if np.any(counts == 0):
        raise ValueError(f"All classes must be present in full dataset; got counts={counts.tolist()}")
    total = float(len(y))
    weights = (total / counts.astype(np.float64)).astype(np.float32)
    return weights, counts


def load_german_credit_raw(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load Statlog German Credit dataset from local CSV or OpenML `credit-g`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        data_dir / "german_credit_synthetic.csv",
        data_dir / "german_credit.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)

    if csv_path is not None:
        df = pd.read_csv(csv_path)
    else:
        fallback_path = data_dir / "german_credit.csv"
        openml_cache = data_dir / "openml_cache"
        bunch = fetch_openml(
            "credit-g",
            version=1,
            as_frame=True,
            parser="auto",
            data_home=str(openml_cache),
        )
        df = bunch.frame.copy()
        df.to_csv(fallback_path, index=False)

    # Rename OpenML column names to paper column names if needed
    if "checking_status" in df.columns:
        df = df.rename(columns=GERMAN_OPENML_TO_PAPER)

    target_col = "class" if "class" in df.columns else df.columns[-1]
    raw_target = df[target_col].astype(str).str.strip().str.lower()
    y = np.where(raw_target.isin(["good", "1"]), 1, 0).astype(np.int64)

    ordered_cols = GERMAN_CAT_COLS + GERMAN_NUM_COLS
    missing = [c for c in ordered_cols if c not in df.columns]
    if missing:
        raise ValueError(f"German Credit dataset missing expected columns: {missing}")

    features_df = df[ordered_cols].copy()
    for col in GERMAN_CAT_COLS:
        features_df[col] = features_df[col].astype(str)
    for col in GERMAN_NUM_COLS:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

    return features_df, y


def _generate_synthetic_bisaid(seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic, schema-compatible synthetic BISAID dataset.

    Exact paper counts:
    - 2,563 records
    - Class distribution: Class 0 (379), Class 1 (1,146), Class 2 (539), Class 3 (499)
    - Categorical: City (225 unique), Province (33 unique), Sector (19 unique)
    - Numerical: Labour, Total Assets, Annual Sales, Financing Needs
    """
    rng = np.random.default_rng(seed)
    class_counts = {0: 379, 1: 1146, 2: 539, 3: 499}
    n_total = sum(class_counts.values())  # 2563

    provinces = [f"Province_{i:02d}" for i in range(1, 34)]  # 33 unique
    cities = [f"City_{i:03d}" for i in range(1, 226)]  # 225 unique
    sectors = [
        "Culinary",
        "Fashion",
        "Agriculture",
        "Retail Trade",
        "Handicrafts",
        "Services",
        "Manufacturing",
        "Fisheries",
        "Livestock",
        "Tourism",
        "Logistics",
        "Construction",
        "Creative Media",
        "Automotive Repair",
        "Health & Beauty",
        "Education",
        "Textiles",
        "Furniture",
        "Technology",
    ]  # 19 unique

    # Map each city deterministically to a province
    city_to_province = {c: provinces[idx % len(provinces)] for idx, c in enumerate(cities)}

    rows = []
    # Class-specific economic profiles so Financing Needs, Annual Sales, and Total Assets
    # are the primary predictors (matching SHAP Figure 9 in Hartomo et al., 2025),
    # while Province and Sector remain weak background/regional indicators.
    profiles = {
        # Class 0 (High risk / minority): high financing needs vs low assets/sales
        0: {"fin": (480.0, 65.0), "sales": (180.0, 50.0), "asset": (160.0, 45.0), "labour": 3.5},
        # Class 1 (Low risk / majority): strong sales & assets, modest financing needs
        1: {"fin": (140.0, 45.0), "sales": (820.0, 110.0), "asset": (900.0, 120.0), "labour": 12.0},
        # Class 2 (Moderate risk): balanced mid-tier MSMEs
        2: {"fin": (290.0, 55.0), "sales": (460.0, 80.0), "asset": (440.0, 80.0), "labour": 7.0},
        # Class 3 (Elevated risk): elevated financing needs with moderate assets
        3: {"fin": (380.0, 60.0), "sales": (310.0, 65.0), "asset": (610.0, 85.0), "labour": 5.0},
    }

    for cls_id, count in class_counts.items():
        prof = profiles[cls_id]
        for i in range(count):
            # Ensure every unique City (225), Province (33), Sector (19) appears
            if cls_id == 1 and i < len(cities):
                city = cities[i]
            else:
                city = cities[int(rng.integers(0, len(cities)))]
            province = city_to_province[city]

            if cls_id == 1 and i < len(sectors):
                sector = sectors[i]
            else:
                sector = sectors[int(rng.integers(0, len(sectors)))]

            # Correlated financial metrics (in IDR millions)
            latent = rng.normal(0.0, 1.0)
            financing_needs = float(max(10.0, prof["fin"][0] + 0.35 * prof["fin"][1] * latent + rng.normal(0.0, prof["fin"][1])))
            annual_sales = float(max(15.0, prof["sales"][0] + 0.35 * prof["sales"][1] * latent + rng.normal(0.0, prof["sales"][1])))
            total_assets = float(max(15.0, prof["asset"][0] + 0.35 * prof["asset"][1] * latent + rng.normal(0.0, prof["asset"][1])))
            labour = int(max(1, np.round(rng.gamma(shape=max(1.5, prof["labour"] / 2.0), scale=2.0))))

            rows.append(
                {
                    "City": city,
                    "Province": province,
                    "Sector": sector,
                    "Labour": labour,
                    "Total Assets": round(total_assets, 2),
                    "Annual Sales": round(annual_sales, 2),
                    "Financing Needs": round(financing_needs, 2),
                    "class": cls_id,
                }
            )

    df = pd.DataFrame(rows)
    assert len(df) == n_total
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def load_bisaid_raw(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, np.ndarray, bool]:
    """Load raw BISAID CSV if dropped into `data/`, else generate/load synthetic fallback."""
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_candidates = [
        data_dir / "bisaid.csv",
        data_dir / "BISAID.csv",
        data_dir / "bisaid_raw.csv",
    ]
    raw_path = next((p for p in raw_candidates if p.exists()), None)

    is_synthetic = False
    if raw_path is not None:
        df = pd.read_csv(raw_path)
        # Drop common ID / metadata columns as described in Section IV-A
        id_substrings = ("ref", "code", "kode", "year", "tahun", "owner", "nama", "name", "id")
        rename_map = {}
        for col in df.columns:
            norm = col.strip().upper().replace(" ", "_")
            if norm in BISAID_RAW_COL_ALIASES:
                rename_map[col] = BISAID_RAW_COL_ALIASES[norm]
        df = df.rename(columns=rename_map)

        keep_set = set(BISAID_CAT_COLS + BISAID_NUM_COLS + ["class"])
        drop_cols = [
            c
            for c in df.columns
            if c not in keep_set and any(tok in c.lower() for tok in id_substrings)
        ]
        if drop_cols:
            df = df.drop(columns=drop_cols)
    else:
        synth_path = data_dir / "bisaid_synthetic.csv"
        if synth_path.exists():
            df = pd.read_csv(synth_path)
        else:
            df = _generate_synthetic_bisaid(seed=42)
            df.to_csv(synth_path, index=False)
        is_synthetic = True

    target_col = "class" if "class" in df.columns else df.columns[-1]
    y_raw = df[target_col]
    if pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(np.int64).to_numpy()
    else:
        _, y = np.unique(y_raw.astype(str), return_inverse=True)
        y = y.astype(np.int64)

    ordered_cols = BISAID_CAT_COLS + BISAID_NUM_COLS
    missing = [c for c in ordered_cols if c not in df.columns]
    if missing:
        raise ValueError(f"BISAID dataset missing expected columns: {missing}")

    features_df = df[ordered_cols].copy()
    for col in BISAID_CAT_COLS:
        features_df[col] = features_df[col].astype(str)
    for col in BISAID_NUM_COLS:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

    return features_df, y, is_synthetic


def load_raw_dataset(dataset_name: str, data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, np.ndarray, DatasetMetadata]:
    """Load raw DataFrame, target array, and full-dataset Eq. (1) class weights."""
    name = dataset_name.strip().lower()
    if name == "german":
        df, y = load_german_credit_raw(data_dir=data_dir)
        cat_cols = list(GERMAN_CAT_COLS)
        num_cols = list(GERMAN_NUM_COLS)
        class_names = list(GERMAN_CLASS_NAMES)
        num_classes = 2
        is_synthetic = False
    elif name == "bisaid":
        df, y, is_synthetic = load_bisaid_raw(data_dir=data_dir)
        cat_cols = list(BISAID_CAT_COLS)
        num_cols = list(BISAID_NUM_COLS)
        num_classes = int(len(np.unique(y)))
        class_names = (
            list(BISAID_CLASS_NAMES)
            if num_classes == 4
            else [f"Class {i}" for i in range(num_classes)]
        )
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose 'german' or 'bisaid'.")

    class_weights, class_counts = compute_paper_class_weights(y, num_classes=num_classes)
    metadata = DatasetMetadata(
        name=name,
        cat_cols=cat_cols,
        num_cols=num_cols,
        class_names=class_names,
        num_classes=num_classes,
        class_weights=class_weights,
        class_counts=class_counts,
        is_synthetic=is_synthetic,
    )
    return df, y, metadata


def engineer_domain_features(
    df: pd.DataFrame, dataset_name: str
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Create domain-specific financial ratios, log-transforms, and interaction features."""
    d = df.copy()
    name = dataset_name.strip().lower()
    if name == "german":
        dur = np.maximum(d["Duration (months)"].astype(float), 1.0)
        amt = np.maximum(d["Credit amount"].astype(float), 0.0)
        age = np.maximum(d["Age (years)"].astype(float), 1.0)
        inst = d["Installment rate"].astype(float)
        d["Credit per Month"] = amt / dur
        d["Monthly Burden"] = d["Credit per Month"] * inst
        d["Credit per Age"] = amt / age
        d["Age to Duration"] = (age * 12.0) / dur
        d["Log Credit Amount"] = np.log1p(amt)
        d["Log Duration"] = np.log1p(dur)
        d["Checking x History"] = (
            d["Status of existing checking"].astype(str) + "__" + d["Credit history"].astype(str)
        )
        d["Checking x Savings"] = (
            d["Status of existing checking"].astype(str) + "__" + d["Savings account"].astype(str)
        )
        cat_cols = list(GERMAN_CAT_COLS) + ["Checking x History", "Checking x Savings"]
        num_cols = list(GERMAN_NUM_COLS) + [
            "Credit per Month",
            "Monthly Burden",
            "Credit per Age",
            "Age to Duration",
            "Log Credit Amount",
            "Log Duration",
        ]
        return d, cat_cols, num_cols
    if name == "bisaid":
        fin = np.maximum(d["Financing Needs"].astype(float), 0.0)
        sales = np.maximum(d["Annual Sales"].astype(float), 1.0)
        assets = np.maximum(d["Total Assets"].astype(float), 1.0)
        labour = np.maximum(d["Labour"].astype(float), 1.0)
        d["Financing to Sales"] = fin / sales
        d["Financing to Assets"] = fin / assets
        d["Assets to Sales"] = assets / sales
        d["Sales per Labour"] = sales / labour
        d["Assets per Labour"] = assets / labour
        d["Log Financing Needs"] = np.log1p(fin)
        d["Log Annual Sales"] = np.log1p(sales)
        d["Log Total Assets"] = np.log1p(assets)
        cat_cols = list(BISAID_CAT_COLS)
        num_cols = list(BISAID_NUM_COLS) + [
            "Financing to Sales",
            "Financing to Assets",
            "Assets to Sales",
            "Sales per Labour",
            "Assets per Labour",
            "Log Financing Needs",
            "Log Annual Sales",
            "Log Total Assets",
        ]
        return d, cat_cols, num_cols
    raise ValueError(f"Unsupported dataset '{dataset_name}'.")


def _fit_and_transform_splits(
    df: pd.DataFrame,
    y: np.ndarray,
    metadata: DatasetMetadata,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> PreparedSplit:
    """Fit imputers, OrdinalEncoder, and MinMaxScaler(-1, 1) strictly on train_idx."""
    raw_train_df = df.iloc[train_idx].reset_index(drop=True)
    raw_val_df = df.iloc[val_idx].reset_index(drop=True)
    raw_test_df = df.iloc[test_idx].reset_index(drop=True)

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    cat_imputer = SimpleImputer(strategy="most_frequent")
    num_imputer = SimpleImputer(strategy="median")

    train_cat_imp = cat_imputer.fit_transform(raw_train_df[metadata.cat_cols].astype(str))
    val_cat_imp = cat_imputer.transform(raw_val_df[metadata.cat_cols].astype(str))
    test_cat_imp = cat_imputer.transform(raw_test_df[metadata.cat_cols].astype(str))

    cat_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64,
    )
    X_train_cat = cat_encoder.fit_transform(train_cat_imp).astype(np.int64)
    X_val_cat = cat_encoder.transform(val_cat_imp).astype(np.int64)
    X_test_cat = cat_encoder.transform(test_cat_imp).astype(np.int64)

    # Reserve index `len(cats)` as an <UNK> embedding slot so unseen categories never fail
    cat_cardinalities = [len(cats) + 1 for cats in cat_encoder.categories_]
    for j, card in enumerate(cat_cardinalities):
        unk_idx = card - 1
        X_val_cat[:, j] = np.where(X_val_cat[:, j] < 0, unk_idx, X_val_cat[:, j])
        X_test_cat[:, j] = np.where(X_test_cat[:, j] < 0, unk_idx, X_test_cat[:, j])

    train_num_imp = num_imputer.fit_transform(raw_train_df[metadata.num_cols].astype(float))
    val_num_imp = num_imputer.transform(raw_val_df[metadata.num_cols].astype(float))
    test_num_imp = num_imputer.transform(raw_test_df[metadata.num_cols].astype(float))

    num_scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_num = num_scaler.fit_transform(train_num_imp).astype(np.float32)
    X_val_num = num_scaler.transform(val_num_imp).astype(np.float32)
    X_test_num = num_scaler.transform(test_num_imp).astype(np.float32)

    # Leakage-free engineered features (fit strictly on raw_train_df)
    eng_tr_df, eng_cat_cols, eng_num_cols = engineer_domain_features(raw_train_df, metadata.name)
    eng_va_df, _, _ = engineer_domain_features(raw_val_df, metadata.name)
    eng_te_df, _, _ = engineer_domain_features(raw_test_df, metadata.name)

    eng_cat_imputer = SimpleImputer(strategy="most_frequent")
    eng_num_imputer = SimpleImputer(strategy="median")

    tr_ecat_imp = eng_cat_imputer.fit_transform(eng_tr_df[eng_cat_cols].astype(str))
    va_ecat_imp = eng_cat_imputer.transform(eng_va_df[eng_cat_cols].astype(str))
    te_ecat_imp = eng_cat_imputer.transform(eng_te_df[eng_cat_cols].astype(str))

    eng_cat_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64,
    )
    X_train_eng_cat = eng_cat_encoder.fit_transform(tr_ecat_imp).astype(np.int64)
    X_val_eng_cat = eng_cat_encoder.transform(va_ecat_imp).astype(np.int64)
    X_test_eng_cat = eng_cat_encoder.transform(te_ecat_imp).astype(np.int64)
    eng_cat_cardinalities = [len(cats) + 1 for cats in eng_cat_encoder.categories_]
    for j, card in enumerate(eng_cat_cardinalities):
        unk_idx = card - 1
        X_val_eng_cat[:, j] = np.where(X_val_eng_cat[:, j] < 0, unk_idx, X_val_eng_cat[:, j])
        X_test_eng_cat[:, j] = np.where(X_test_eng_cat[:, j] < 0, unk_idx, X_test_eng_cat[:, j])

    tr_enum_imp = eng_num_imputer.fit_transform(eng_tr_df[eng_num_cols].astype(float))
    va_enum_imp = eng_num_imputer.transform(eng_va_df[eng_num_cols].astype(float))
    te_enum_imp = eng_num_imputer.transform(eng_te_df[eng_num_cols].astype(float))

    eng_power_scaler = PowerTransformer()
    X_train_eng_num = eng_power_scaler.fit_transform(tr_enum_imp).astype(np.float32)
    X_val_eng_num = eng_power_scaler.transform(va_enum_imp).astype(np.float32)
    X_test_eng_num = eng_power_scaler.transform(te_enum_imp).astype(np.float32)

    eng_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    tr_ohe = eng_ohe.fit_transform(tr_ecat_imp)
    va_ohe = eng_ohe.transform(va_ecat_imp)
    te_ohe = eng_ohe.transform(te_ecat_imp)

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    eng_target_encoder = TargetEncoder(smooth="auto", cv=inner_cv)
    tr_te = eng_target_encoder.fit_transform(
        pd.DataFrame(tr_ecat_imp, columns=eng_cat_cols), y_train
    )
    va_te = eng_target_encoder.transform(pd.DataFrame(va_ecat_imp, columns=eng_cat_cols))
    te_te = eng_target_encoder.transform(pd.DataFrame(te_ecat_imp, columns=eng_cat_cols))

    X_train_hybrid = np.hstack([tr_ohe, tr_te, X_train_eng_num]).astype(np.float32)
    X_val_hybrid = np.hstack([va_ohe, va_te, X_val_eng_num]).astype(np.float32)
    X_test_hybrid = np.hstack([te_ohe, te_te, X_test_eng_num]).astype(np.float32)

    return PreparedSplit(
        metadata=metadata,
        cat_cardinalities=cat_cardinalities,
        X_train_cat=X_train_cat,
        X_train_num=X_train_num,
        y_train=y_train,
        X_val_cat=X_val_cat,
        X_val_num=X_val_num,
        y_val=y_val,
        X_test_cat=X_test_cat,
        X_test_num=X_test_num,
        y_test=y_test,
        raw_train_df=raw_train_df,
        raw_val_df=raw_val_df,
        raw_test_df=raw_test_df,
        cat_imputer=cat_imputer,
        num_imputer=num_imputer,
        cat_encoder=cat_encoder,
        num_scaler=num_scaler,
        eng_cat_cols=eng_cat_cols,
        eng_num_cols=eng_num_cols,
        eng_cat_cardinalities=eng_cat_cardinalities,
        X_train_eng_cat=X_train_eng_cat,
        X_train_eng_num=X_train_eng_num,
        X_val_eng_cat=X_val_eng_cat,
        X_val_eng_num=X_val_eng_num,
        X_test_eng_cat=X_test_eng_cat,
        X_test_eng_num=X_test_eng_num,
        X_train_hybrid=X_train_hybrid,
        X_val_hybrid=X_val_hybrid,
        X_test_hybrid=X_test_hybrid,
        eng_cat_imputer=eng_cat_imputer,
        eng_num_imputer=eng_num_imputer,
        eng_cat_encoder=eng_cat_encoder,
        eng_power_scaler=eng_power_scaler,
        eng_ohe=eng_ohe,
        eng_target_encoder=eng_target_encoder,
    )


def prepare_stratified_split(
    dataset_name: str,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
) -> PreparedSplit:
    """Perform strict 80:10:10 stratified train/val/test split with leakage-free preprocessing."""
    df, y, metadata = load_raw_dataset(dataset_name, data_dir=data_dir)
    indices = np.arange(len(df))

    train_idx, temp_idx, _, y_temp = train_test_split(
        indices,
        y,
        test_size=0.20,
        stratify=y,
        random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed,
    )
    return _fit_and_transform_splits(df, y, metadata, train_idx, val_idx, test_idx)


def prepare_kfold_splits(
    dataset_name: str,
    n_splits: int = 10,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
) -> List[PreparedSplit]:
    """Generate stratified K-fold splits (with inner 10% validation split from train fold)."""
    df, y, metadata = load_raw_dataset(dataset_name, data_dir=data_dir)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    folds: List[PreparedSplit] = []
    for fold_id, (train_val_idx, test_idx) in enumerate(skf.split(df, y)):
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.10,
            stratify=y[train_val_idx],
            random_state=seed + fold_id,
        )
        folds.append(_fit_and_transform_splits(df, y, metadata, train_idx, val_idx, test_idx))
    return folds
