"""Training, checkpointing, comparative experimentation, and 10-fold stratified CV
for Unweighted vs. Weighted Loss TabTransformer.
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
    plot_loss_curves,
    plot_roc_curves,
    plot_split_distribution,
    save_comparison_tables,
)
from src.model import PAPER_HYPERPARAMS, TabTransformer, TabTransformerConfig, build_tabtransformer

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
) -> Tuple[TabTransformer, Dict[str, Any]]:
    """Load a saved TabTransformer checkpoint."""
    if device is None:
        device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = TabTransformerConfig(**ckpt["config"])
    model = build_tabtransformer(
        cat_cardinalities=ckpt["cat_cardinalities"],
        num_continuous=ckpt["num_continuous"],
        config=config,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _resolve_config(dataset_name: str, epochs: Optional[int] = None) -> TabTransformerConfig:
    base = PAPER_HYPERPARAMS[dataset_name.lower()]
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
    """Train and evaluate Unweighted vs. Weighted TabTransformer on 80:10:10 split."""
    results_dir.mkdir(parents=True, exist_ok=True)
    split = prepare_stratified_split(dataset_name, seed=seed, data_dir=data_dir)
    config = _resolve_config(split.metadata.name, epochs=epochs)
    device = get_device()

    print(f"\n=== Dataset: {split.metadata.name.upper()} (synthetic={split.metadata.is_synthetic}) ===")
    print(f"Full class counts : {split.metadata.class_counts.tolist()}")
    print(f"Eq. (1) weights   : {[round(float(w), 4) for w in split.metadata.class_weights]}")
    print(f"Split sizes       : train={len(split.y_train)}, val={len(split.y_val)}, test={len(split.y_test)}")
    print(f"Hyperparameters   : {asdict(config)}")

    plot_split_distribution(split, results_dir)

    baseline_ckpt = results_dir / f"{split.metadata.name}_unweighted_best.pt"
    weighted_ckpt = results_dir / f"{split.metadata.name}_weighted_best.pt"

    print("\n--- Training Baseline (Unweighted CrossEntropyLoss) ---")
    baseline_out = train_single_model(
        split=split,
        config=config,
        use_weighted_loss=False,
        checkpoint_path=baseline_ckpt,
        seed=seed,
        device=device,
    )

    print("\n--- Training Proposed (Weighted CrossEntropyLoss) ---")
    weighted_out = train_single_model(
        split=split,
        config=config,
        use_weighted_loss=True,
        checkpoint_path=weighted_ckpt,
        seed=seed,
        device=device,
    )

    baseline_probs = predict_probabilities(
        baseline_out.model, split.X_test_cat, split.X_test_num, device=device
    )
    weighted_probs = predict_probabilities(
        weighted_out.model, split.X_test_cat, split.X_test_num, device=device
    )

    baseline_res = evaluate_predictions(
        y_true=split.y_test,
        y_prob=baseline_probs,
        class_names=split.metadata.class_names,
        model_label="Unweighted TabTransformer",
    )
    weighted_res = evaluate_predictions(
        y_true=split.y_test,
        y_prob=weighted_probs,
        class_names=split.metadata.class_names,
        model_label="Weighted Loss TabTransformer",
    )

    csv_path, md_path = save_comparison_tables(
        baseline_res=baseline_res,
        weighted_res=weighted_res,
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

    print(f"\n=== Test Set Results ({split.metadata.name.upper()}) ===")
    print(
        f"Unweighted | Acc={baseline_res.accuracy * 100:.2f}% | "
        f"AUC={baseline_res.roc_auc:.4f} | MacroF1={baseline_res.macro_f1:.4f} | "
        f"MacroF2={baseline_res.macro_f2:.4f} | BestEpoch={baseline_out.best_epoch}"
    )
    print(
        f"Weighted   | Acc={weighted_res.accuracy * 100:.2f}% | "
        f"AUC={weighted_res.roc_auc:.4f} | MacroF1={weighted_res.macro_f1:.4f} | "
        f"MacroF2={weighted_res.macro_f2:.4f} | BestEpoch={weighted_out.best_epoch}"
    )
    print(f"Saved comparison table: {md_path}")

    return {
        "split": split,
        "config": config,
        "baseline_out": baseline_out,
        "weighted_out": weighted_out,
        "baseline_res": baseline_res,
        "weighted_res": weighted_res,
        "artifacts": {
            "comparison_csv": csv_path,
            "comparison_md": md_path,
            "loss_plot": loss_plot,
            "roc_plot": roc_plot,
            "cm_plot": cm_plot,
            "baseline_ckpt": baseline_ckpt,
            "weighted_ckpt": weighted_ckpt,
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
    """Run 10-fold Stratified Cross-Validation comparing Unweighted vs. Weighted models."""
    results_dir.mkdir(parents=True, exist_ok=True)
    folds = prepare_kfold_splits(dataset_name, n_splits=n_splits, seed=seed, data_dir=data_dir)
    meta = folds[0].metadata
    config = _resolve_config(meta.name, epochs=epochs)
    device = get_device()

    print(f"\n=== {n_splits}-Fold Stratified CV: {meta.name.upper()} ===")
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

        base_probs = predict_probabilities(
            base_out.model, fold_split.X_test_cat, fold_split.X_test_num, device=device
        )
        w_probs = predict_probabilities(
            w_out.model, fold_split.X_test_cat, fold_split.X_test_num, device=device
        )

        base_eval = evaluate_predictions(fold_split.y_test, base_probs, meta.class_names, "Unweighted")
        w_eval = evaluate_predictions(fold_split.y_test, w_probs, meta.class_names, "Weighted")

        rec = {
            "Fold": fold_idx,
            "Unweighted_Acc": base_eval.accuracy,
            "Weighted_Acc": w_eval.accuracy,
            "Unweighted_AUC": base_eval.roc_auc,
            "Weighted_AUC": w_eval.roc_auc,
            "Unweighted_MacroF1": base_eval.macro_f1,
            "Weighted_MacroF1": w_eval.macro_f1,
            "Unweighted_MacroF2": base_eval.macro_f2,
            "Weighted_MacroF2": w_eval.macro_f2,
            "Unweighted_Class0_Recall": float(base_eval.per_class_recall[0]),
            "Weighted_Class0_Recall": float(w_eval.per_class_recall[0]),
            "Unweighted_Class0_Precision": float(base_eval.per_class_precision[0]),
            "Weighted_Class0_Precision": float(w_eval.per_class_precision[0]),
        }
        records.append(rec)
        print(
            f"  Fold {fold_idx:2d}/{n_splits} | "
            f"Unweighted Acc={base_eval.accuracy * 100:.2f}% AUC={base_eval.roc_auc:.4f} | "
            f"Weighted Acc={w_eval.accuracy * 100:.2f}% AUC={w_eval.roc_auc:.4f}"
        )

    cv_df = pd.DataFrame(records)
    cv_csv = results_dir / f"{meta.name}_cv_summary.csv"
    cv_df.to_csv(cv_csv, index=False)

    summary_rows = []
    metric_pairs = [
        ("Accuracy", "Unweighted_Acc", "Weighted_Acc"),
        ("ROC-AUC", "Unweighted_AUC", "Weighted_AUC"),
        ("Macro F1", "Unweighted_MacroF1", "Weighted_MacroF1"),
        ("Macro F2", "Unweighted_MacroF2", "Weighted_MacroF2"),
        ("Minority Class (0) Recall", "Unweighted_Class0_Recall", "Weighted_Class0_Recall"),
        ("Minority Class (0) Precision", "Unweighted_Class0_Precision", "Weighted_Class0_Precision"),
    ]
    for label, u_col, w_col in metric_pairs:
        summary_rows.append(
            {
                "Metric": label,
                "Unweighted (Mean ± Std)": f"{cv_df[u_col].mean():.4f} ± {cv_df[u_col].std():.4f}",
                "Weighted (Mean ± Std)": f"{cv_df[w_col].mean():.4f} ± {cv_df[w_col].std():.4f}",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    cv_md = results_dir / f"{meta.name}_cv_summary.md"
    md_text = "\n".join(
        [
            f"# {meta.name.upper()} — {n_splits}-Fold Stratified Cross-Validation Summary",
            "",
            "| Metric | Unweighted (Mean ± Std) | Weighted (Mean ± Std) |",
            "| --- | --- | --- |",
            *[
                f"| {r['Metric']} | {r['Unweighted (Mean ± Std)']} | {r['Weighted (Mean ± Std)']} |"
                for r in summary_rows
            ],
            "",
        ]
    )
    cv_md.write_text(md_text, encoding="utf-8")
    print(f"\nSaved {n_splits}-fold CV summary: {cv_md}")

    return {"cv_df": cv_df, "summary_df": summary_df, "cv_csv": cv_csv, "cv_md": cv_md}
