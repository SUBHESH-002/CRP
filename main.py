"""CLI entrypoint for Weighted Loss TabTransformer + XAI credit risk pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import DATA_DIR, prepare_stratified_split
from src.explain import run_shap_analysis
from src.train import (
    RESULTS_DIR,
    get_device,
    load_checkpoint,
    load_hybrid_bundle,
    run_comparative_experiment,
    run_cross_validation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Weighted Loss TabTransformer with SHAP XAI (Hartomo et al., IEEE Access 2025)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="german",
        choices=["german", "bisaid"],
        help="Target dataset: 'german' (Statlog German Credit) or 'bisaid' (Indonesian MSME).",
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="Run 10-fold Stratified Cross-Validation comparing Unweighted vs. Weighted Loss.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Run post-modeling SHAP KernelExplainer global and local borrower explanations.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count override (defaults to paper setting: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified splitting and training (default: 42).",
    )
    parser.add_argument(
        "--borrower-idx",
        type=int,
        default=0,
        help="Test-split borrower index for local SHAP waterfall & report (default: 0).",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip 80:10:10 training when running --explain with an existing checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(RESULTS_DIR)
    data_dir = Path(DATA_DIR)

    split = None
    explain_model = None

    if not args.skip_train:
        exp_out = run_comparative_experiment(
            dataset_name=args.dataset,
            seed=args.seed,
            epochs=args.epochs,
            data_dir=data_dir,
            results_dir=results_dir,
        )
        split = exp_out["split"]
        explain_model = exp_out.get("hybrid_bundle", exp_out["weighted_out"].model)

    if args.cv:
        run_cross_validation(
            dataset_name=args.dataset,
            n_splits=10,
            seed=args.seed,
            epochs=args.epochs,
            data_dir=data_dir,
            results_dir=results_dir,
        )

    if args.explain:
        if split is None:
            split = prepare_stratified_split(args.dataset, seed=args.seed, data_dir=data_dir)
        if explain_model is None:
            hyb_path = results_dir / f"{args.dataset}_hybrid_bundle.pkl"
            ft_path = results_dir / f"{args.dataset}_ft_weighted_best.pt"
            ckpt_path = results_dir / f"{args.dataset}_weighted_best.pt"
            if hyb_path.exists() and ft_path.exists():
                explain_model = load_hybrid_bundle(args.dataset, results_dir=results_dir, device=get_device())
            elif ckpt_path.exists():
                explain_model, _ = load_checkpoint(ckpt_path, device=get_device())
            else:
                raise FileNotFoundError(
                    f"No trained checkpoint found under {results_dir}. Run without --skip-train first."
                )

        run_shap_analysis(
            model=explain_model,
            split=split,
            results_dir=results_dir,
            device=get_device(),
            borrower_idx=args.borrower_idx,
        )


if __name__ == "__main__":
    main()
