"""Unit and integration tests for Weighted Loss TabTransformer + XAI pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data_loader import prepare_stratified_split
from src.evaluate import compute_f2_score, evaluate_predictions
from src.explain import PurePythonKernelShap, TabTransformerShapWrapper, combine_encoded_features
from src.model import (
    ENHANCED_HYPERPARAMS,
    PAPER_HYPERPARAMS,
    build_ft_tabtransformer,
    build_tabtransformer,
)
from src.train import compute_tempered_weights, train_ft_ensemble, train_single_model


def test_german_credit_weights_and_split():
    split = prepare_stratified_split("german", seed=42)
    assert len(split.y_train) == 800
    assert len(split.y_val) == 100
    assert len(split.y_test) == 100
    assert split.metadata.class_counts.tolist() == [300, 700]
    assert np.allclose(split.metadata.class_weights, [1000 / 300, 1000 / 700], atol=1e-4)

    # Check stratified class proportions across train/val/test
    assert np.bincount(split.y_train).tolist() == [240, 560]
    assert np.bincount(split.y_val).tolist() == [30, 70]
    assert np.bincount(split.y_test).tolist() == [30, 70]

    # Scaler fit on train only -> train bounds in [-1, 1]
    assert split.X_train_num.min() >= -1.0 - 1e-5
    assert split.X_train_num.max() <= 1.0 + 1e-5


def test_bisaid_synthetic_schema_and_weights():
    split = prepare_stratified_split("bisaid", seed=42)
    assert len(split.y_train) + len(split.y_val) + len(split.y_test) == 2563
    assert split.metadata.class_counts.tolist() == [379, 1146, 539, 499]
    expected = np.array([2563 / 379, 2563 / 1146, 2563 / 539, 2563 / 499], dtype=np.float32)
    assert np.allclose(split.metadata.class_weights, expected, atol=1e-4)
    assert len(split.metadata.cat_cols) == 3
    assert len(split.metadata.num_cols) == 4


def test_tabtransformer_forward_and_paper_configs():
    for ds_name in ("german", "bisaid"):
        split = prepare_stratified_split(ds_name, seed=42)
        cfg = PAPER_HYPERPARAMS[ds_name]
        model = build_tabtransformer(
            cat_cardinalities=split.cat_cardinalities,
            num_continuous=len(split.metadata.num_cols),
            config=cfg,
        )
        cat_t = torch.tensor(split.X_train_cat[:16], dtype=torch.long)
        num_t = torch.tensor(split.X_train_num[:16], dtype=torch.float32)
        logits = model(cat_t, num_t)
        assert logits.shape == (16, cfg.dim_out)


def test_f2_score_and_metrics():
    p = np.array([0.8, 0.9])
    r = np.array([0.9, 0.8])
    f2 = compute_f2_score(p, r)
    expected = (5 * p * r) / (4 * p + r)
    assert np.allclose(f2, expected, atol=1e-6)

    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.1, 0.9]])
    res = evaluate_predictions(y_true, y_prob, ["Bad", "Good"], "test")
    assert res.accuracy == 1.0
    assert res.roc_auc == 1.0
    assert res.macro_f2 == 1.0


def test_short_training_and_shap_wrapper(tmp_path):
    split = prepare_stratified_split("german", seed=42)
    cfg = PAPER_HYPERPARAMS["german"]
    short_cfg = type(cfg)(
        dim=cfg.dim,
        dim_out=cfg.dim_out,
        depth=cfg.depth,
        heads=cfg.heads,
        attn_dropout=cfg.attn_dropout,
        ff_dropout=cfg.ff_dropout,
        mlp_dropout=cfg.mlp_dropout,
        batch_size=cfg.batch_size,
        epochs=2,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    ckpt_path = tmp_path / "weighted.pt"
    out = train_single_model(
        split=split,
        config=short_cfg,
        use_weighted_loss=True,
        checkpoint_path=ckpt_path,
        seed=42,
        verbose=False,
    )
    assert ckpt_path.exists()
    wrapper = TabTransformerShapWrapper(
        out.model, split.cat_cardinalities, torch.device("cpu")
    )
    # Pass float-perturbed categorical indices (simulating KernelExplainer + kmeans)
    x_comb = combine_encoded_features(split.X_test_cat[:5], split.X_test_num[:5])
    x_comb[:, : len(split.cat_cardinalities)] += 0.37
    probs = wrapper.predict_proba(x_comb)
    assert probs.shape == (5, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_ft_tabtransformer_and_engineered_features(tmp_path):
    for ds_name in ("german", "bisaid"):
        split = prepare_stratified_split(ds_name, seed=42)
        assert split.X_train_eng_num is not None
        assert split.X_train_hybrid is not None
        cfg = ENHANCED_HYPERPARAMS[ds_name]
        model = build_ft_tabtransformer(
            cat_cardinalities=split.eng_cat_cardinalities,
            num_continuous=len(split.eng_num_cols),
            config=cfg,
        )
        cat_t = torch.tensor(split.X_train_eng_cat[:16], dtype=torch.long)
        num_t = torch.tensor(split.X_train_eng_num[:16], dtype=torch.float32)
        logits = model(cat_t, num_t)
        assert logits.shape == (16, cfg.dim_out)

    # Verify tempered weights normalization
    tw = compute_tempered_weights(np.array([3.3333, 1.4286]), power=0.75)
    assert np.isclose(np.mean(tw), 1.0, atol=1e-5)
    assert tw[0] > tw[1]

    # Verify pure-Python KernelSHAP satisfies local accuracy
    split = prepare_stratified_split("german", seed=42)
    cfg = ENHANCED_HYPERPARAMS["german"]
    short_cfg = type(cfg)(
        dim=cfg.dim,
        dim_out=cfg.dim_out,
        depth=cfg.depth,
        heads=cfg.heads,
        attn_dropout=cfg.attn_dropout,
        ff_dropout=cfg.ff_dropout,
        mlp_dropout=cfg.mlp_dropout,
        batch_size=cfg.batch_size,
        epochs=2,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    ft_out = train_ft_ensemble(
        split=split,
        config=short_cfg,
        n_bags=1,
        checkpoint_path=tmp_path / "ft.pt",
        seed=42,
        verbose=False,
    )
    assert (tmp_path / "ft.pt").exists()
    wrapper = TabTransformerShapWrapper(
        ft_out.models[0], split.eng_cat_cardinalities, torch.device("cpu")
    )
    x_bg = combine_encoded_features(split.X_train_eng_cat[:10], split.X_train_eng_num[:10])
    x_eval = combine_encoded_features(split.X_test_eng_cat[:2], split.X_test_eng_num[:2])
    explainer = PurePythonKernelShap(wrapper.predict_proba, x_bg, seed=42)
    sv = explainer.shap_values(x_eval, nsamples=60)
    assert sv.shape == (2, x_eval.shape[1], 2)
    # Local accuracy: sum of SHAP values + expected_value == model prediction
    preds = wrapper.predict_proba(x_eval)
    reconstructed = explainer.expected_value[None, :] + sv.sum(axis=1)
    assert np.allclose(reconstructed, preds, atol=1e-4)
