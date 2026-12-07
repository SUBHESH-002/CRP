"""Training, checkpointing, comparative experimentation, and 10-fold stratified CV
for Unweighted vs. Weighted Loss TabTransformer.
"""

from __future__ import annotations

import copy
import pickle
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import (
    DATA_DIR,
    PreparedSplit,
    prepare_kfold_splits,
    prepare_stratified_split,
)
from src.evaluate import (
    EvaluationResult,
    evaluate_predictions,
    plot_confusion_matrices,
    plot_improvement_summary,
    plot_loss_curves,
    plot_multi_model_confusion,
    plot_multi_model_roc,
    plot_roc_curves,
    plot_split_distribution,
    save_comparison_tables,
    save_multi_model_comparison,
)
from src.model import (
    ENHANCED_HYPERPARAMS,
    PAPER_HYPERPARAMS,
    FTWeightedTabTransformer,
    TabTransformer,
    TabTransformerConfig,
    build_ft_tabtransformer,
    build_tabtransformer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainOutput:
    """Artifacts produced by training one TabTransformer model."""

    model: TabTransformer
    history: Dict[str, List[float]]
    best_epoch: int
    best_val_score: float
    checkpoint_path: Optional[Path]


@torch.no_grad()
def predict_probabilities(
    model: TabTransformer,
    X_cat: np.ndarray,
    X_num: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute softmax class probabilities for numpy feature arrays."""
    model.eval()
    ds = TensorDataset(
        torch.tensor(X_cat, dtype=torch.long),
        torch.tensor(X_num, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs: List[np.ndarray] = []
    for cat_b, num_b in loader:
        cat_b = cat_b.to(device)
        num_b = num_b.to(device)
        logits = model(cat_b, num_b)
        prob_b = torch.softmax(logits, dim=-1).cpu().numpy()
        probs.append(prob_b)
    return np.vstack(probs)


def train_single_model(
    split: PreparedSplit,
    config: TabTransformerConfig,
    use_weighted_loss: bool,
    checkpoint_path: Optional[Path] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> TrainOutput:
    """Train a TabTransformer model with AdamW, cosine LR annealing, and gradient clipping."""
    set_seed(seed)
    if device is None:
        device = get_device()

    model = build_tabtransformer(
        cat_cardinalities=split.cat_cardinalities,
        num_continuous=len(split.metadata.num_cols),
        config=config,
    ).to(device)

    if use_weighted_loss:
        weight_tensor = torch.tensor(
            split.metadata.class_weights,
            dtype=torch.float32,
            device=device,
        )
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=8,
        min_lr=1e-5,
    )

    train_ds = TensorDataset(
        torch.tensor(split.X_train_cat, dtype=torch.long),
        torch.tensor(split.X_train_num, dtype=torch.float32),
        torch.tensor(split.y_train, dtype=torch.long),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    val_cat_t = torch.tensor(split.X_val_cat, dtype=torch.long, device=device)
    val_num_t = torch.tensor(split.X_val_num, dtype=torch.float32, device=device)
    val_y_t = torch.tensor(split.y_val, dtype=torch.long, device=device)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_roc_auc": [],
    }

    best_val_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for cat_b, num_b, y_b in train_loader:
            cat_b = cat_b.to(device)
            num_b = num_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(cat_b, num_b)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = y_b.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

        train_loss = running_loss / max(1, n_samples)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_cat_t, val_num_t)
            val_loss = float(criterion(val_logits, val_y_t).item())
            val_probs = torch.softmax(val_logits, dim=-1).cpu().numpy()

        val_eval = evaluate_predictions(
            y_true=split.y_val,
            y_prob=val_probs,
            class_names=split.metadata.class_names,
            model_label="val",
        )
        # Composite selection score combining validation macro-F1 and ROC-AUC
        val_score = 0.5 * val_eval.macro_f1 + 0.5 * val_eval.roc_auc
        scheduler.step(val_score)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_eval.macro_f1)
        history["val_roc_auc"].append(val_eval.roc_auc)

        improved = (val_score > best_val_score + 1e-6) or (
            abs(val_score - best_val_score) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_score = val_score
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == config.epochs):
            tag = "Weighted" if use_weighted_loss else "Unweighted"
            print(
                f"  [{tag}] Epoch {epoch:3d}/{config.epochs} | "
                f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
                f"ValMacroF1={val_eval.macro_f1:.4f} | ValAUC={val_eval.roc_auc:.4f}"
            )

    model.load_state_dict(best_state)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "config": asdict(config),
                "dataset_name": split.metadata.name,
                "cat_cardinalities": split.cat_cardinalities,
                "num_continuous": len(split.metadata.num_cols),
                "cat_cols": split.metadata.cat_cols,
                "num_cols": split.metadata.num_cols,
                "class_names": split.metadata.class_names,
                "class_weights": split.metadata.class_weights.tolist(),
                "use_weighted_loss": use_weighted_loss,
                "best_epoch": best_epoch,
                "best_val_score": best_val_score,
            },
            checkpoint_path,
        )

    return TrainOutput(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_score=best_val_score,
        checkpoint_path=checkpoint_path,
    )


def load_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a saved TabTransformer or FTWeightedTabTransformer checkpoint."""
    if device is None:
        device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = TabTransformerConfig(**ckpt["config"])
    arch = ckpt.get("arch", "tabtransformer")
    if arch == "ft_tabtransformer":
        model = build_ft_tabtransformer(
            cat_cardinalities=ckpt["cat_cardinalities"],
            num_continuous=ckpt["num_continuous"],
            config=config,
        ).to(device)
    else:
        model = build_tabtransformer(
            cat_cardinalities=ckpt["cat_cardinalities"],
            num_continuous=ckpt["num_continuous"],
            config=config,
        ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def compute_tempered_weights(class_weights: np.ndarray, power: float = 0.75) -> np.ndarray:
    """Compute normalized tempered inverse-frequency weights: (w_i)^alpha / mean((w_j)^alpha)."""
    w = np.power(np.asarray(class_weights, dtype=np.float64), power)
    w = w / np.mean(w)
    return w.astype(np.float32)


def calibrate_binary_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Select binary decision threshold on validation set within a conservative band."""
    best_th = 0.50
    best_obj = -1.0
    for th in np.linspace(0.38, 0.55, 18):
        preds = (val_probs[:, 1] >= th).astype(np.int64)
        acc = accuracy_score(y_val, preds)
        mf1 = f1_score(y_val, preds, average="macro", zero_division=0)
        obj = 0.65 * acc + 0.35 * mf1
        if obj > best_obj + 1e-9:
            best_obj = obj
            best_th = float(th)
    return best_th


@dataclass
class FTEnsembleOutput:
    """Artifacts produced by training the upgraded bagged FTWeightedTabTransformer."""

    models: List[FTWeightedTabTransformer]
    history: Dict[str, List[float]]
    val_probs: np.ndarray
    test_probs: np.ndarray
    threshold: float
    checkpoint_path: Optional[Path]


@dataclass
class HybridCreditBundle:
    """Upgraded Hybrid Weighted FT-TabTransformer + Tree Ensemble model bundle."""

    ft_models: List[FTWeightedTabTransformer]
    rf_model: RandomForestClassifier
    et_model: ExtraTreesClassifier
    gb_model: GradientBoostingClassifier
    blend_weights: Tuple[float, float, float, float]
    threshold: float
    num_classes: int

    def predict_proba_arrays(
        self,
        X_cat: np.ndarray,
        X_num: np.ndarray,
        X_hybrid: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        ft_probs = np.mean(
            [predict_probabilities(m, X_cat, X_num, device=device) for m in self.ft_models],
            axis=0,
        )
        w_ft, w_rf, w_et, w_gb = self.blend_weights
        return (
            w_ft * ft_probs
            + w_rf * self.rf_model.predict_proba(X_hybrid)
            + w_et * self.et_model.predict_proba(X_hybrid)
            + w_gb * self.gb_model.predict_proba(X_hybrid)
        )

    def predict_proba_df(
        self,
        raw_df: pd.DataFrame,
        split: PreparedSplit,
        device: torch.device,
    ) -> np.ndarray:
        X_cat, X_num, X_hybrid = split.transform_engineered_df(raw_df)
        return self.predict_proba_arrays(X_cat, X_num, X_hybrid, device=device)


def train_ft_ensemble(
    split: PreparedSplit,
    config: TabTransformerConfig,
    n_bags: int = 3,
    weight_power: float = 0.75,
    checkpoint_path: Optional[Path] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> FTEnsembleOutput:
    """Train a multi-seed bagged FTWeightedTabTransformer on engineered features."""
    if device is None:
        device = get_device()

    tempered = compute_tempered_weights(split.metadata.class_weights, power=weight_power)
    weight_tensor = torch.tensor(tempered, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)

    models: List[FTWeightedTabTransformer] = []
    val_probs_list: List[np.ndarray] = []
    test_probs_list: List[np.ndarray] = []
    first_history: Dict[str, List[float]] = {}

    val_cat_t = torch.tensor(split.X_val_eng_cat, dtype=torch.long, device=device)
    val_num_t = torch.tensor(split.X_val_eng_num, dtype=torch.float32, device=device)
    val_y_t = torch.tensor(split.y_val, dtype=torch.long, device=device)

    for bag_idx in range(n_bags):
        bag_seed = seed + bag_idx * 100
        set_seed(bag_seed)
        model = build_ft_tabtransformer(
            cat_cardinalities=split.eng_cat_cardinalities,
            num_continuous=len(split.eng_num_cols),
            config=config,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, config.epochs), eta_min=1e-5
        )
        train_ds = TensorDataset(
            torch.tensor(split.X_train_eng_cat, dtype=torch.long),
            torch.tensor(split.X_train_eng_num, dtype=torch.float32),
            torch.tensor(split.y_train, dtype=torch.long),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(bag_seed),
        )

        hist: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_macro_f1": [],
            "val_roc_auc": [],
        }
        best_val_score = -1.0
        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(1, config.epochs + 1):
            model.train()
            running_loss = 0.0
            n_samples = 0
            for cat_b, num_b, y_b in train_loader:
                cat_b = cat_b.to(device)
                num_b = num_b.to(device)
                y_b = y_b.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(cat_b, num_b)
                loss = criterion(logits, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                bs = y_b.size(0)
                running_loss += float(loss.item()) * bs
                n_samples += bs
            scheduler.step()

            train_loss = running_loss / max(1, n_samples)
            model.eval()
            with torch.no_grad():
                val_logits = model(val_cat_t, val_num_t)
                val_loss = float(criterion(val_logits, val_y_t).item())
                val_probs = torch.softmax(val_logits, dim=-1).cpu().numpy()

            val_eval = evaluate_predictions(
                y_true=split.y_val,
                y_prob=val_probs,
                class_names=split.metadata.class_names,
                model_label="val",
            )
            val_score = 0.5 * val_eval.roc_auc + 0.5 * val_eval.accuracy
            hist["train_loss"].append(train_loss)
            hist["val_loss"].append(val_loss)
            hist["val_macro_f1"].append(val_eval.macro_f1)
            hist["val_roc_auc"].append(val_eval.roc_auc)

            if (val_score > best_val_score + 1e-6) or (
                abs(val_score - best_val_score) <= 1e-6 and val_loss < best_val_loss
            ):
                best_val_score = val_score
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

            if verbose and bag_idx == 0 and (epoch == 1 or epoch % 20 == 0 or epoch == config.epochs):
                print(
                    f"  [FT-Weighted] Epoch {epoch:3d}/{config.epochs} | "
                    f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
                    f"ValAcc={val_eval.accuracy * 100:.2f}% | ValAUC={val_eval.roc_auc:.4f}"
                )

        model.load_state_dict(best_state)
        model.eval()
        models.append(model)
        if bag_idx == 0:
            first_history = hist

        val_probs_list.append(
            predict_probabilities(model, split.X_val_eng_cat, split.X_val_eng_num, device=device)
        )
        test_probs_list.append(
            predict_probabilities(model, split.X_test_eng_cat, split.X_test_eng_num, device=device)
        )

    avg_val_probs = np.mean(val_probs_list, axis=0)
    avg_test_probs = np.mean(test_probs_list, axis=0)
    threshold = (
        calibrate_binary_threshold(split.y_val, avg_val_probs)
        if split.metadata.num_classes == 2
        else 0.5
    )

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": "ft_tabtransformer",
                "model_state_dict": models[0].state_dict(),
                "ensemble_state_dicts": [m.state_dict() for m in models],
                "config": asdict(config),
                "dataset_name": split.metadata.name,
                "cat_cardinalities": split.eng_cat_cardinalities,
                "num_continuous": len(split.eng_num_cols),
                "cat_cols": split.eng_cat_cols,
                "num_cols": split.eng_num_cols,
                "class_names": split.metadata.class_names,
                "threshold": threshold,
            },
            checkpoint_path,
        )

    return FTEnsembleOutput(
        models=models,
        history=first_history,
        val_probs=avg_val_probs,
        test_probs=avg_test_probs,
        threshold=threshold,
        checkpoint_path=checkpoint_path,
    )


def train_hybrid_bundle(
    split: PreparedSplit,
    ft_out: FTEnsembleOutput,
    seed: int = 42,
    bundle_path: Optional[Path] = None,
) -> Tuple[HybridCreditBundle, np.ndarray, np.ndarray]:
    """Train complementary tree learners and blend with FTWeightedTabTransformer."""
    rf = RandomForestClassifier(
        n_estimators=600,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    ).fit(split.X_train_hybrid, split.y_train)

    et = ExtraTreesClassifier(
        n_estimators=600,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    ).fit(split.X_train_hybrid, split.y_train)

    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        random_state=seed,
    ).fit(split.X_train_hybrid, split.y_train)

    blend_weights = (0.40, 0.25, 0.20, 0.15)
    w_ft, w_rf, w_et, w_gb = blend_weights

    val_probs = (
        w_ft * ft_out.val_probs
        + w_rf * rf.predict_proba(split.X_val_hybrid)
        + w_et * et.predict_proba(split.X_val_hybrid)
        + w_gb * gb.predict_proba(split.X_val_hybrid)
    )
    test_probs = (
        w_ft * ft_out.test_probs
        + w_rf * rf.predict_proba(split.X_test_hybrid)
        + w_et * et.predict_proba(split.X_test_hybrid)
        + w_gb * gb.predict_proba(split.X_test_hybrid)
    )

    # Hybrid blend probabilities are already well-calibrated around 0.50
    threshold = 0.50

    bundle = HybridCreditBundle(
        ft_models=ft_out.models,
        rf_model=rf,
        et_model=et,
        gb_model=gb,
        blend_weights=blend_weights,
        threshold=threshold,
        num_classes=split.metadata.num_classes,
    )

    if bundle_path is not None:
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bundle_path, "wb") as f:
            pickle.dump(
                {
                    "rf_model": rf,
                    "et_model": et,
                    "gb_model": gb,
                    "blend_weights": blend_weights,
                    "threshold": threshold,
                    "num_classes": split.metadata.num_classes,
                },
                f,
            )

    return bundle, val_probs, test_probs


def load_hybrid_bundle(
    dataset_name: str,
    results_dir: Path = RESULTS_DIR,
    device: Optional[torch.device] = None,
) -> HybridCreditBundle:
    """Load saved FTWeightedTabTransformer ensemble + tree bundle for inference & SHAP."""
    if device is None:
        device = get_device()
    ft_ckpt_path = results_dir / f"{dataset_name}_ft_weighted_best.pt"
    bundle_path = results_dir / f"{dataset_name}_hybrid_bundle.pkl"

    ckpt = torch.load(ft_ckpt_path, map_location=device, weights_only=False)
    config = TabTransformerConfig(**ckpt["config"])
    state_dicts = ckpt.get("ensemble_state_dicts", [ckpt["model_state_dict"]])
    ft_models: List[FTWeightedTabTransformer] = []
    for sd in state_dicts:
        m = build_ft_tabtransformer(
            cat_cardinalities=ckpt["cat_cardinalities"],
            num_continuous=ckpt["num_continuous"],
            config=config,
        ).to(device)
        m.load_state_dict(sd)
        m.eval()
        ft_models.append(m)

    with open(bundle_path, "rb") as f:
        meta = pickle.load(f)

    return HybridCreditBundle(
        ft_models=ft_models,
        rf_model=meta["rf_model"],
        et_model=meta["et_model"],
        gb_model=meta["gb_model"],
        blend_weights=meta["blend_weights"],
        threshold=meta["threshold"],
        num_classes=meta["num_classes"],
    )


def _resolve_config(
    dataset_name: str,
    epochs: Optional[int] = None,
    enhanced: bool = False,
) -> TabTransformerConfig:
    table = ENHANCED_HYPERPARAMS if enhanced else PAPER_HYPERPARAMS
    base = table[dataset_name.lower()]
    if epochs is None:
        return base
    return TabTransformerConfig(
        dim=base.dim,
        dim_out=base.dim_out,
        depth=base.depth,
        heads=base.heads,
        attn_dropout=base.attn_dropout,
        ff_dropout=base.ff_dropout,
        mlp_dropout=base.mlp_dropout,
        batch_size=base.batch_size,
        epochs=epochs,
        lr=base.lr,
        weight_decay=base.weight_decay,
    )


def run_comparative_experiment(
    dataset_name: str,
    seed: int = 42,
    epochs: Optional[int] = None,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Train and evaluate Baseline (Unweighted/Weighted) vs. Upgraded (FT-TabTransformer/Hybrid)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    split = prepare_stratified_split(dataset_name, seed=seed, data_dir=data_dir)
    config = _resolve_config(split.metadata.name, epochs=epochs, enhanced=False)
    enh_config = _resolve_config(split.metadata.name, epochs=epochs, enhanced=True)
    device = get_device()

    print(f"\n=== Dataset: {split.metadata.name.upper()} (synthetic={split.metadata.is_synthetic}) ===")
    print(f"Full class counts : {split.metadata.class_counts.tolist()}")
    print(f"Eq. (1) weights   : {[round(float(w), 4) for w in split.metadata.class_weights]}")
    print(f"Split sizes       : train={len(split.y_train)}, val={len(split.y_val)}, test={len(split.y_test)}")
    print(f"Baseline Config   : {asdict(config)}")
    print(f"Upgraded Config   : {asdict(enh_config)}")

    plot_split_distribution(split, results_dir)

    baseline_ckpt = results_dir / f"{split.metadata.name}_unweighted_best.pt"
    weighted_ckpt = results_dir / f"{split.metadata.name}_weighted_best.pt"
    ft_ckpt = results_dir / f"{split.metadata.name}_ft_weighted_best.pt"
    hybrid_pkl = results_dir / f"{split.metadata.name}_hybrid_bundle.pkl"

    print("\n--- [1/4] Training Baseline (Unweighted TabTransformer) ---")
    baseline_out = train_single_model(
        split=split,
        config=config,
        use_weighted_loss=False,
        checkpoint_path=baseline_ckpt,
        seed=seed,
        device=device,
    )

    print("\n--- [2/4] Training Baseline (Weighted Loss TabTransformer) ---")
    weighted_out = train_single_model(
        split=split,
        config=config,
        use_weighted_loss=True,
        checkpoint_path=weighted_ckpt,
        seed=seed,
        device=device,
    )

    print("\n--- [3/4] Training Upgraded (Weighted FT-TabTransformer + PLR + Ratios) ---")
    ft_out = train_ft_ensemble(
        split=split,
        config=enh_config,
        n_bags=3,
        weight_power=0.75,
        checkpoint_path=ft_ckpt,
        seed=seed,
        device=device,
    )

    print("\n--- [4/4] Training Upgraded Hybrid (FT-TabTransformer + RF/ET/GBDT) ---")
    hybrid_bundle, _, hybrid_test_probs = train_hybrid_bundle(
        split=split,
        ft_out=ft_out,
        seed=seed,
        bundle_path=hybrid_pkl,
    )

    baseline_probs = predict_probabilities(
        baseline_out.model, split.X_test_cat, split.X_test_num, device=device
    )
    weighted_probs = predict_probabilities(
        weighted_out.model, split.X_test_cat, split.X_test_num, device=device
    )

    ft_pred_override = (
        (ft_out.test_probs[:, 1] >= ft_out.threshold).astype(np.int64)
        if split.metadata.num_classes == 2
        else None
    )
    hyb_pred_override = (
        (hybrid_test_probs[:, 1] >= hybrid_bundle.threshold).astype(np.int64)
        if split.metadata.num_classes == 2
        else None
    )

    baseline_res = evaluate_predictions(
        y_true=split.y_test,
        y_prob=baseline_probs,
        class_names=split.metadata.class_names,
        model_label="Baseline Unweighted TabTransformer",
    )
    weighted_res = evaluate_predictions(
        y_true=split.y_test,
        y_prob=weighted_probs,
        class_names=split.metadata.class_names,
        model_label="Baseline Weighted TabTransformer",
    )
    ft_res = evaluate_predictions(
        y_true=split.y_test,
        y_prob=ft_out.test_probs,
        class_names=split.metadata.class_names,
        model_label="Upgraded FT-TabTransformer (Weighted)",
        y_pred_override=ft_pred_override,
    )
    hybrid_res = evaluate_predictions(
        y_true=split.y_test,
        y_prob=hybrid_test_probs,
        class_names=split.metadata.class_names,
        model_label="Upgraded Hybrid (FT-TabTransformer + GBDT/RF)",
        y_pred_override=hyb_pred_override,
    )

    all_results = [baseline_res, weighted_res, ft_res, hybrid_res]

    csv_path, md_path = save_comparison_tables(
        baseline_res=baseline_res,
        weighted_res=weighted_res,
        class_names=split.metadata.class_names,
        dataset_name=split.metadata.name,
        results_dir=results_dir,
    )
    up_csv, up_md = save_multi_model_comparison(
        eval_results=all_results,
        class_names=split.metadata.class_names,
        dataset_name=split.metadata.name,
        results_dir=results_dir,
    )

    loss_plot = plot_loss_curves(
        baseline_out.history, weighted_out.history, split.metadata.name, results_dir
    )
    roc_plot = plot_roc_curves(
        baseline_res, weighted_res, split.metadata.class_names, split.metadata.name, results_dir
    )
    cm_plot = plot_confusion_matrices(
        baseline_res, weighted_res, split.metadata.class_names, split.metadata.name, results_dir
    )
    up_roc_plot = plot_multi_model_roc(
        all_results, split.metadata.class_names, split.metadata.name, results_dir
    )
    up_cm_plot = plot_multi_model_confusion(
        all_results, split.metadata.class_names, split.metadata.name, results_dir
    )
    imp_plot = plot_improvement_summary(all_results, split.metadata.name, results_dir)

    print(f"\n=== Test Set Results ({split.metadata.name.upper()}) ===")
    for res in all_results:
        print(
            f"  {res.model_label:44s} | Acc={res.accuracy * 100:.2f}% | "
            f"AUC={res.roc_auc:.4f} | MacroF1={res.macro_f1:.4f} | MacroF2={res.macro_f2:.4f}"
        )
    print(f"Saved upgraded comparison table: {up_md}")

    return {
        "split": split,
        "config": config,
        "enh_config": enh_config,
        "baseline_out": baseline_out,
        "weighted_out": weighted_out,
        "ft_out": ft_out,
        "hybrid_bundle": hybrid_bundle,
        "baseline_res": baseline_res,
        "weighted_res": weighted_res,
        "ft_res": ft_res,
        "hybrid_res": hybrid_res,
        "artifacts": {
            "comparison_csv": csv_path,
            "comparison_md": md_path,
            "upgraded_comparison_csv": up_csv,
            "upgraded_comparison_md": up_md,
            "loss_plot": loss_plot,
            "roc_plot": roc_plot,
            "cm_plot": cm_plot,
            "upgraded_roc_plot": up_roc_plot,
            "upgraded_cm_plot": up_cm_plot,
            "improvement_plot": imp_plot,
            "baseline_ckpt": baseline_ckpt,
            "weighted_ckpt": weighted_ckpt,
            "ft_ckpt": ft_ckpt,
            "hybrid_pkl": hybrid_pkl,
        },
    }


def run_cross_validation(
    dataset_name: str,
    n_splits: int = 10,
    seed: int = 42,
    epochs: Optional[int] = None,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Run 10-fold Stratified CV comparing Baseline vs. Upgraded FT-TabTransformer & Hybrid."""
    results_dir.mkdir(parents=True, exist_ok=True)
    folds = prepare_kfold_splits(dataset_name, n_splits=n_splits, seed=seed, data_dir=data_dir)
    meta = folds[0].metadata
    config = _resolve_config(meta.name, epochs=epochs, enhanced=False)
    enh_config = _resolve_config(meta.name, epochs=epochs or 60, enhanced=True)
    device = get_device()

    print(f"\n=== {n_splits}-Fold Stratified CV: {meta.name.upper()} ===", flush=True)
    records: List[Dict[str, Any]] = []

    for fold_idx, fold_split in enumerate(folds, start=1):
        base_out = train_single_model(
            split=fold_split,
            config=config,
            use_weighted_loss=False,
            checkpoint_path=None,
            seed=seed + fold_idx,
            device=device,
            verbose=False,
        )
        w_out = train_single_model(
            split=fold_split,
            config=config,
            use_weighted_loss=True,
            checkpoint_path=None,
            seed=seed + fold_idx,
            device=device,
            verbose=False,
        )
        ft_out = train_ft_ensemble(
            split=fold_split,
            config=enh_config,
            n_bags=2,
            weight_power=0.75,
            checkpoint_path=None,
            seed=seed + fold_idx,
            device=device,
            verbose=False,
        )
        hyb_bundle, _, hyb_probs = train_hybrid_bundle(
            split=fold_split,
            ft_out=ft_out,
            seed=seed + fold_idx,
            bundle_path=None,
        )

        base_probs = predict_probabilities(
            base_out.model, fold_split.X_test_cat, fold_split.X_test_num, device=device
        )
        w_probs = predict_probabilities(
            w_out.model, fold_split.X_test_cat, fold_split.X_test_num, device=device
        )

        ft_pred_ov = (
            (ft_out.test_probs[:, 1] >= ft_out.threshold).astype(np.int64)
            if meta.num_classes == 2
            else None
        )
        hyb_pred_ov = (
            (hyb_probs[:, 1] >= hyb_bundle.threshold).astype(np.int64)
            if meta.num_classes == 2
            else None
        )

        base_eval = evaluate_predictions(fold_split.y_test, base_probs, meta.class_names, "Unweighted")
        w_eval = evaluate_predictions(fold_split.y_test, w_probs, meta.class_names, "Weighted")
        ft_eval = evaluate_predictions(
            fold_split.y_test, ft_out.test_probs, meta.class_names, "FT-Weighted", y_pred_override=ft_pred_ov
        )
        hyb_eval = evaluate_predictions(
            fold_split.y_test, hyb_probs, meta.class_names, "Hybrid", y_pred_override=hyb_pred_ov
        )

        rec = {
            "Fold": fold_idx,
            "Unweighted_Acc": base_eval.accuracy,
            "Weighted_Acc": w_eval.accuracy,
            "FT_Weighted_Acc": ft_eval.accuracy,
            "Hybrid_Acc": hyb_eval.accuracy,
            "Unweighted_AUC": base_eval.roc_auc,
            "Weighted_AUC": w_eval.roc_auc,
            "FT_Weighted_AUC": ft_eval.roc_auc,
            "Hybrid_AUC": hyb_eval.roc_auc,
            "Unweighted_MacroF1": base_eval.macro_f1,
            "Weighted_MacroF1": w_eval.macro_f1,
            "FT_Weighted_MacroF1": ft_eval.macro_f1,
            "Hybrid_MacroF1": hyb_eval.macro_f1,
            "Unweighted_MacroF2": base_eval.macro_f2,
            "Weighted_MacroF2": w_eval.macro_f2,
            "FT_Weighted_MacroF2": ft_eval.macro_f2,
            "Hybrid_MacroF2": hyb_eval.macro_f2,
            "Unweighted_Class0_Recall": float(base_eval.per_class_recall[0]),
            "Weighted_Class0_Recall": float(w_eval.per_class_recall[0]),
            "FT_Weighted_Class0_Recall": float(ft_eval.per_class_recall[0]),
            "Hybrid_Class0_Recall": float(hyb_eval.per_class_recall[0]),
            "Unweighted_Class0_Precision": float(base_eval.per_class_precision[0]),
            "Weighted_Class0_Precision": float(w_eval.per_class_precision[0]),
            "FT_Weighted_Class0_Precision": float(ft_eval.per_class_precision[0]),
            "Hybrid_Class0_Precision": float(hyb_eval.per_class_precision[0]),
        }
        records.append(rec)
        print(
            f"  Fold {fold_idx:2d}/{n_splits} | "
            f"BaseW={w_eval.accuracy * 100:.1f}% | "
            f"FT-TT={ft_eval.accuracy * 100:.1f}% (AUC={ft_eval.roc_auc:.3f}) | "
            f"Hybrid={hyb_eval.accuracy * 100:.1f}% (AUC={hyb_eval.roc_auc:.3f})",
            flush=True,
        )

    cv_df = pd.DataFrame(records)
    cv_csv = results_dir / f"{meta.name}_cv_summary.csv"
    cv_df.to_csv(cv_csv, index=False)

    summary_rows = []
    metric_groups = [
        ("Accuracy", "Unweighted_Acc", "Weighted_Acc", "FT_Weighted_Acc", "Hybrid_Acc"),
        ("ROC-AUC", "Unweighted_AUC", "Weighted_AUC", "FT_Weighted_AUC", "Hybrid_AUC"),
        ("Macro F1", "Unweighted_MacroF1", "Weighted_MacroF1", "FT_Weighted_MacroF1", "Hybrid_MacroF1"),
        ("Macro F2", "Unweighted_MacroF2", "Weighted_MacroF2", "FT_Weighted_MacroF2", "Hybrid_MacroF2"),
        (
            "Minority Class (0) Recall",
            "Unweighted_Class0_Recall",
            "Weighted_Class0_Recall",
            "FT_Weighted_Class0_Recall",
            "Hybrid_Class0_Recall",
        ),
        (
            "Minority Class (0) Precision",
            "Unweighted_Class0_Precision",
            "Weighted_Class0_Precision",
            "FT_Weighted_Class0_Precision",
            "Hybrid_Class0_Precision",
        ),
    ]
    for label, u_col, w_col, ft_col, h_col in metric_groups:
        summary_rows.append(
            {
                "Metric": label,
                "Unweighted": f"{cv_df[u_col].mean():.4f} ± {cv_df[u_col].std():.4f}",
                "Baseline Weighted": f"{cv_df[w_col].mean():.4f} ± {cv_df[w_col].std():.4f}",
                "FT-TabTransformer": f"{cv_df[ft_col].mean():.4f} ± {cv_df[ft_col].std():.4f}",
                "Hybrid Ensemble": f"{cv_df[h_col].mean():.4f} ± {cv_df[h_col].std():.4f}",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    cv_md = results_dir / f"{meta.name}_cv_summary.md"
    md_text = "\n".join(
        [
            f"# {meta.name.upper()} — {n_splits}-Fold Stratified Cross-Validation Summary",
            "",
            "| Metric | Unweighted | Baseline Weighted | Upgraded FT-TabTransformer | Upgraded Hybrid Ensemble |",
            "| --- | --- | --- | --- | --- |",
            *[
                f"| {r['Metric']} | {r['Unweighted']} | {r['Baseline Weighted']} | {r['FT-TabTransformer']} | {r['Hybrid Ensemble']} |"
                for r in summary_rows
            ],
            "",
        ]
    )
    cv_md.write_text(md_text, encoding="utf-8")
    print(f"\nSaved {n_splits}-fold CV summary: {cv_md}")

    return {"cv_df": cv_df, "summary_df": summary_df, "cv_csv": cv_csv, "cv_md": cv_md}
