"""Lightweight unit tests for Phase 03 Tasks P03.03 & P03.04 (CNN-BiLSTM port, registry, and loss).

Designed to run in < 10 seconds on local CPU (protecting user laptop hardware) while rigorously
verifying:
  1. Model registry (`build_model_from_config`, `BaseEEGForecastingModel`, `ModelForwardOutput`).
  2. Dual input format exact parity (`[B, 5, 22, 1280]` vs `[B, 1280, 110]`), dynamic channels/steps.
  3. Exact TF/Keras asymmetric `SAME` 1D padding on both even (`1280`) and odd (`1279`, `1277`) lengths.
  4. Keras BN/LN semantics (`eps=1e-3`, `bn_momentum=0.01`), `TemporalInputDropout`, `unit_forget_bias=True`,
     and exact parameter count audit (`71,937` Keras equivalent vs `72,001` PyTorch cuDNN dual-bias trainable).
  5. Deterministic assigned-weight layer-by-layer forward parity against an independent pure-math reference
     (`max_abs_err < 1e-5` across Conv1d `SAME`, BN, BiLSTM forward+backward concat, LN, Dense, fusion).
  6. Elementwise `AsymmetricFocalHuberLoss`: hand-calculated exact value (`0.067185688...`), `(B,)`, `(B, 1)`,
     `B=1`, `e==0.0` finite zero gradient for `gamma=1.5` & `gamma=0.5`, shape-mismatch & `NaN`/`Inf` rejections,
     `sample_weight` semantics, AMP `fp16`/`bf16` stability, and multi-step training loss decrease.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models import (
    BaseEEGForecastingModel,
    CNNBiLSTMConfig,
    CNNBiLSTMEntropyModel,
    ModelForwardOutput,
    SamePadConv1d,
    TemporalInputDropout,
    build_model_from_config,
    compute_tf_same_pad_1d,
    list_registered_models,
)
from src.training.losses import AsymmetricFocalHuberLoss


# ---------------------------------------------------------------------------
# 1. Registry, Dual Input Parity, Dynamic Shapes & Strided SAME Padding
# ---------------------------------------------------------------------------


def test_registry_and_dual_input_layout_exact_parity() -> None:
    assert "cnn_bilstm" in list_registered_models()
    torch.manual_seed(42)
    model = build_model_from_config({"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 22})
    assert isinstance(model, BaseEEGForecastingModel)
    assert isinstance(model, CNNBiLSTMEntropyModel)
    assert model.model_id == "cnn_bilstm"
    model.eval()

    # Exact Layer-4 cache 4D layout [B, 5, 22, 1280] vs v17 3D layout [B, 1280, 110].
    x_4d = torch.randn(3, 5, 22, 1280, dtype=torch.float32)
    x_3d_v17 = x_4d.permute(0, 3, 1, 2).reshape(3, 1280, 110).contiguous()
    x_ent = torch.randn(3, 66, dtype=torch.float32)

    with torch.no_grad():
        out_4d = model(x_4d, x_ent)
        out_3d = model(x_3d_v17, x_ent)

    assert isinstance(out_4d, ModelForwardOutput)
    assert out_4d.urgency.shape == (3,)
    assert out_4d.logits.shape == (3,)
    assert torch.all((out_4d.urgency > 0.0) & (out_4d.urgency < 1.0))
    assert torch.allclose(out_4d.urgency, torch.sigmoid(out_4d.logits), atol=1e-7)
    assert torch.equal(out_4d.logits, out_3d.logits)
    assert torch.equal(out_4d.urgency, out_3d.urgency)

    # Dynamic patient montage & full-rate 256 Hz sequence length support (zero hardcoding!).
    model_dyn = build_model_from_config({"model_id": "cnn_bilstm", "n_bands": 4, "n_channels": 18})
    model_dyn.eval()
    with torch.no_grad():
        out_dyn = model_dyn(torch.randn(2, 4, 18, 2560), torch.randn(2, 54))
    assert out_dyn.urgency.shape == (2,)
    assert out_dyn.logits.shape == (2,)

    with pytest.raises(KeyError, match="Unknown model_id"):
        build_model_from_config({"model_id": "nonexistent_arch"})


def test_strided_tf_same_padding_even_and_odd_lengths() -> None:
    # Exact Keras asymmetric padding for v17 conv1(k=7, s=2) and conv2(k=5, s=2) on T=1280:
    assert compute_tf_same_pad_1d(1280, kernel_size=7, stride=2) == (2, 3)
    assert compute_tf_same_pad_1d(640, kernel_size=5, stride=2) == (1, 2)
    # Odd lengths:
    assert compute_tf_same_pad_1d(1279, kernel_size=7, stride=2) == (3, 3)
    assert compute_tf_same_pad_1d(1277, kernel_size=7, stride=2) == (3, 3)
    assert compute_tf_same_pad_1d(639, kernel_size=5, stride=2) == (2, 2)

    c1 = SamePadConv1d(10, 32, kernel_size=7, stride=2)
    c2 = SamePadConv1d(32, 64, kernel_size=5, stride=2)
    pool = torch.nn.MaxPool1d(4)

    for seq_len in (1280, 1279, 1277, 2560, 65):
        x = torch.randn(2, 10, seq_len)
        y1 = c1(x)
        assert y1.shape == (2, 32, math.ceil(seq_len / 2))
        y2 = c2(y1)
        assert y2.shape == (2, 64, math.ceil(y1.shape[-1] / 2))
        yp = pool(y2)
        assert yp.shape == (2, 64, y2.shape[-1] // 4)


# ---------------------------------------------------------------------------
# 2. Keras Normalization, Variational LSTM Input Dropout, Initializers & Params
# ---------------------------------------------------------------------------


def test_keras_parity_defaults_dropout_initializers_and_param_counts() -> None:
    torch.manual_seed(7)
    model = CNNBiLSTMEntropyModel(CNNBiLSTMConfig(n_bands=5, n_channels=22))

    # Normalization semantics matching Keras defaults
    assert model.bn1.eps == pytest.approx(1e-3)
    assert model.bn1.momentum == pytest.approx(0.01)
    assert model.bn2.eps == pytest.approx(1e-3)
    assert model.bn2.momentum == pytest.approx(0.01)
    assert model.ln_lstm.eps == pytest.approx(1e-3)

    # LSTM unit_forget_bias=True & orthogonal recurrent weights
    h = 32
    for suffix in ("_l0", "_l0_reverse"):
        b_total = getattr(model.bilstm, f"bias_ih{suffix}") + getattr(model.bilstm, f"bias_hh{suffix}")
        assert torch.allclose(b_total[:h], torch.zeros(h))
        assert torch.allclose(b_total[h : 2 * h], torch.ones(h))
        assert torch.allclose(b_total[2 * h :], torch.zeros(2 * h))
        w_hh = getattr(model.bilstm, f"weight_hh{suffix}").detach()
        # Column-orthonormal: W^T W == I_32
        gram = w_hh.T @ w_hh
        assert torch.allclose(gram, torch.eye(h), atol=1e-5)

    # TemporalInputDropout actually drops inputs in train() with identical mask across T (variational)!
    drop_var = TemporalInputDropout(p=0.5, timestep_locked=True)
    drop_var.train()
    torch.manual_seed(123)
    ones = torch.ones(4, 20, 64)
    dropped = drop_var(ones)
    assert torch.any(dropped == 0.0)
    # Timestep-locked mask: every timestep t has identical mask pattern to t=0!
    assert torch.equal(dropped, dropped[:, :1, :].expand_as(dropped))
    drop_var.eval()
    assert torch.equal(drop_var(ones), ones)

    # Exact parameter breakdown audit matching pipeline_3e_v17 (71,937 Keras total vs 72,001+192 PyTorch cuDNN)
    summary = model.architecture_summary(time_steps=1280, n_bands=5, n_channels=22)
    assert summary["shape_flow"]["c1_out"] == ["B", 32, 640]
    assert summary["shape_flow"]["c2_out"] == ["B", 64, 320]
    assert summary["shape_flow"]["pool_out"] == ["B", 64, 80]
    assert summary["shape_flow"]["bilstm_concat_out"] == ["B", 64]
    assert summary["trainable_params_pytorch"] == 72_001
    assert summary["bn_float_running_buffers"] == 192
    assert summary["cudnn_dual_bias_extra_params"] == 256
    assert summary["keras_v17_trainable_equivalent"] == 71_745
    assert summary["keras_v17_total_equivalent"] == 71_937
    assert summary["parity_notes"]["cudnn_eligible"] is True


# ---------------------------------------------------------------------------
# 3. Deterministic Assigned-Weight Layer-by-Layer Forward Parity (< 1e-5)
# ---------------------------------------------------------------------------


def _manual_lstm_unidirectional_np(
    x: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    reverse: bool = False,
) -> np.ndarray:
    """Independent NumPy LSTM implementation returning final hidden state [B, H]."""
    b, t_len, _ = x.shape
    h_dim = w_hh.shape[1]
    h_t = np.zeros((b, h_dim), dtype=np.float64)
    c_t = np.zeros((b, h_dim), dtype=np.float64)
    bias = (b_ih + b_hh).astype(np.float64)
    w_ih64 = w_ih.astype(np.float64)
    w_hh64 = w_hh.astype(np.float64)
    steps = range(t_len - 1, -1, -1) if reverse else range(t_len)
    for t in steps:
        xt = x[:, t, :].astype(np.float64)
        gates = xt @ w_ih64.T + h_t @ w_hh64.T + bias
        i_g = 1.0 / (1.0 + np.exp(-gates[:, 0:h_dim]))
        f_g = 1.0 / (1.0 + np.exp(-gates[:, h_dim : 2 * h_dim]))
        g_g = np.tanh(gates[:, 2 * h_dim : 3 * h_dim])
        o_g = 1.0 / (1.0 + np.exp(-gates[:, 3 * h_dim : 4 * h_dim]))
        c_t = f_g * c_t + i_g * g_g
        h_t = o_g * np.tanh(c_t)
    return h_t


def test_deterministic_assigned_weight_forward_parity() -> None:
    """Assign deterministic weights/running-stats and verify exact forward parity (< 1e-5) vs pure math."""
    cfg = CNNBiLSTMConfig(
        n_bands=2,
        n_channels=3,
        conv1_filters=4,
        conv2_filters=6,
        lstm_hidden=5,
        temporal_proj_dim=4,
        entropy_hidden1=8,
        entropy_hidden2=4,
        fusion_hidden=6,
    )
    torch.manual_seed(101)
    model = CNNBiLSTMEntropyModel(cfg)
    model.eval()

    # Assign non-trivial running stats & affine parameters on BN1, BN2, LN to exercise full normalization math!
    with torch.no_grad():
        model.bn1.running_mean.copy_(torch.linspace(-0.2, 0.3, 4))
        model.bn1.running_var.copy_(torch.linspace(0.5, 1.5, 4))
        model.bn1.weight.copy_(torch.linspace(0.8, 1.2, 4))
        model.bn1.bias.copy_(torch.linspace(-0.1, 0.1, 4))

        model.bn2.running_mean.copy_(torch.linspace(-0.3, 0.2, 6))
        model.bn2.running_var.copy_(torch.linspace(0.6, 1.8, 6))
        model.bn2.weight.copy_(torch.linspace(0.9, 1.3, 6))
        model.bn2.bias.copy_(torch.linspace(-0.05, 0.15, 6))

        model.ln_lstm.weight.copy_(torch.linspace(0.7, 1.4, 10))
        model.ln_lstm.bias.copy_(torch.linspace(-0.2, 0.2, 10))

    x_4d = torch.randn(2, 2, 3, 32, dtype=torch.float32)
    x_ent = torch.randn(2, 9, dtype=torch.float32)
    with torch.no_grad():
        out = model(x_4d, x_ent)

    # Independent step-by-step NumPy/Keras-math reference forward pass
    def _conv1d_same_np(x_bct: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
        k = w.shape[2]
        pl, pr = compute_tf_same_pad_1d(x_bct.shape[2], k, stride)
        xp = np.pad(x_bct, ((0, 0), (0, 0), (pl, pr)), mode="constant")
        out_len = (xp.shape[2] - k) // stride + 1
        y = np.zeros((x_bct.shape[0], w.shape[0], out_len), dtype=np.float64)
        for i in range(out_len):
            seg = xp[:, :, i * stride : i * stride + k]  # [B, C_in, K]
            y[:, :, i] = np.einsum("bck,ock->bo", seg, w) + b
        return y

    def _bn_eval_np(x_bct: np.ndarray, bn: torch.nn.BatchNorm1d) -> np.ndarray:
        mean = bn.running_mean.detach().numpy()[None, :, None].astype(np.float64)
        var = bn.running_var.detach().numpy()[None, :, None].astype(np.float64)
        g = bn.weight.detach().numpy()[None, :, None].astype(np.float64)
        b = bn.bias.detach().numpy()[None, :, None].astype(np.float64)
        return (x_bct - mean) / np.sqrt(var + bn.eps) * g + b

    t_np = x_4d.numpy().astype(np.float64).reshape(2, 6, 32)
    t_np = _conv1d_same_np(t_np, model.c1.weight.detach().numpy().astype(np.float64), model.c1.bias.detach().numpy().astype(np.float64), 2)
    t_np = np.maximum(_bn_eval_np(t_np, model.bn1), 0.0)
    t_np = _conv1d_same_np(t_np, model.c2.weight.detach().numpy().astype(np.float64), model.c2.bias.detach().numpy().astype(np.float64), 2)
    t_np = np.maximum(_bn_eval_np(t_np, model.bn2), 0.0)
    # MaxPool1d(4): [2, 6, 8] -> [2, 6, 2]
    t_np = t_np.reshape(2, 6, 2, 4).max(axis=3)
    t_seq = np.transpose(t_np, (0, 2, 1))  # [2, 2, 6]

    h_fwd = _manual_lstm_unidirectional_np(
        t_seq,
        model.bilstm.weight_ih_l0.detach().numpy(),
        model.bilstm.weight_hh_l0.detach().numpy(),
        model.bilstm.bias_ih_l0.detach().numpy(),
        model.bilstm.bias_hh_l0.detach().numpy(),
        reverse=False,
    )
    h_bwd = _manual_lstm_unidirectional_np(
        t_seq,
        model.bilstm.weight_ih_l0_reverse.detach().numpy(),
        model.bilstm.weight_hh_l0_reverse.detach().numpy(),
        model.bilstm.bias_ih_l0_reverse.detach().numpy(),
        model.bilstm.bias_hh_l0_reverse.detach().numpy(),
        reverse=True,
    )
    t_bi = np.concatenate([h_fwd, h_bwd], axis=-1)
    # LayerNorm(eps=1e-3)
    ln_m = t_bi.mean(axis=-1, keepdims=True)
    ln_v = t_bi.var(axis=-1, keepdims=True)
    t_ln = (t_bi - ln_m) / np.sqrt(ln_v + 1e-3) * model.ln_lstm.weight.detach().numpy() + model.ln_lstm.bias.detach().numpy()
    t_proj = np.maximum(t_ln @ model.t_proj.weight.detach().numpy().T + model.t_proj.bias.detach().numpy(), 0.0)

    e_np = x_ent.numpy().astype(np.float64)
    e_np = np.maximum(e_np @ model.e1.weight.detach().numpy().T + model.e1.bias.detach().numpy(), 0.0)
    e_np = np.maximum(e_np @ model.e2.weight.detach().numpy().T + model.e2.bias.detach().numpy(), 0.0)

    m_np = np.concatenate([t_proj, e_np], axis=-1)
    m_np = np.maximum(m_np @ model.h1.weight.detach().numpy().T + model.h1.bias.detach().numpy(), 0.0)
    ref_logits = (m_np @ model.urgency_head.weight.detach().numpy().T + model.urgency_head.bias.detach().numpy()).squeeze(-1)
    ref_urgency = 1.0 / (1.0 + np.exp(-ref_logits))

    max_logit_err = float(np.max(np.abs(out.logits.numpy() - ref_logits)))
    max_urg_err = float(np.max(np.abs(out.urgency.numpy() - ref_urgency)))
    assert max_logit_err < 1e-5, f"Logit parity error too high: {max_logit_err}"
    assert max_urg_err < 1e-5, f"Urgency parity error too high: {max_urg_err}"


# ---------------------------------------------------------------------------
# 4. Elementwise AsymmetricFocalHuberLoss (Task P03.04)
# ---------------------------------------------------------------------------


def test_asymmetric_focal_huber_loss_hand_calculated_and_branches() -> None:
    # Exact hand-calculated verification from Task P03.04 specification:
    # targets=[0.8, 0.0], predictions=[0.3, 0.2], delta=0.5, gamma=1.5, alpha_fn=3.0, alpha_fp=1.0
    # Sample 0: e=0.5 (<=0.5) -> H=0.125, f=0.5**1.5, a=3.0 -> 0.13258252147247765
    # Sample 1: e=-0.2 (|e|<=0.5) -> H=0.02, f=0.2**1.5, a=1.0 -> 0.0017888543819998318
    # Mean: 0.06718568792723874
    expected_0 = 3.0 * (0.5 ** 1.5) * 0.125
    expected_1 = 1.0 * (0.2 ** 1.5) * 0.02
    expected_mean = 0.5 * (expected_0 + expected_1)
    assert abs(expected_mean - 0.06718568792723874) < 1e-12

    targets = torch.tensor([0.8, 0.0], dtype=torch.float32)
    preds = torch.tensor([0.3, 0.2], dtype=torch.float32)
    logits = torch.logit(preds)

    loss_prob_mean = AsymmetricFocalHuberLoss(from_logits=False, reduction="mean")
    loss_prob_none = AsymmetricFocalHuberLoss(from_logits=False, reduction="none")
    loss_logit_mean = AsymmetricFocalHuberLoss(from_logits=True, reduction="mean")

    val_mean = float(loss_prob_mean(preds, targets).item())
    val_logit = float(loss_logit_mean(logits, targets).item())
    val_none = loss_prob_none(preds, targets)

    assert val_mean == pytest.approx(expected_mean, abs=1e-7)
    assert val_logit == pytest.approx(expected_mean, abs=1e-6)
    assert val_none.shape == (2,)
    assert float(val_none[0].item()) == pytest.approx(expected_0, abs=1e-7)
    assert float(val_none[1].item()) == pytest.approx(expected_1, abs=1e-7)

    # Matching (B, 1) and B=1 shapes
    val_2d = loss_prob_mean(preds.unsqueeze(1), targets.unsqueeze(1))
    assert float(val_2d.item()) == pytest.approx(expected_mean, abs=1e-7)
    val_b1 = loss_prob_mean(preds[:1], targets[:1])
    assert float(val_b1.item()) == pytest.approx(expected_0, abs=1e-7)

    # Linear Huber branch (|e| > delta = 0.5): target=1.0, pred=0.1 -> e=0.9
    e_lin = 0.9
    exp_lin = 3.0 * (e_lin ** 1.5) * (0.5 * (e_lin - 0.25))
    val_lin = float(loss_prob_mean(torch.tensor([0.1]), torch.tensor([1.0])).item())
    assert val_lin == pytest.approx(exp_lin, abs=1e-6)

    # Sample weights: normalized weighted mean invariant to constant scaling
    w = torch.tensor([4.0, 1.0], dtype=torch.float32)
    exp_w = (4.0 * expected_0 + 1.0 * expected_1) / 5.0
    assert float(loss_prob_mean(preds, targets, sample_weight=w).item()) == pytest.approx(exp_w, abs=1e-7)
    assert float(loss_prob_mean(preds, targets, sample_weight=w * 10.0).item()) == pytest.approx(exp_w, abs=1e-7)
    none_w = loss_prob_none(preds, targets, sample_weight=w)
    assert float(none_w[0].item()) == pytest.approx(4.0 * expected_0, abs=1e-7)


def test_loss_zero_error_autodiff_shape_mismatch_nan_and_amp_stability() -> None:
    # 1. Exact e == 0.0 MUST produce finite grad == 0.0 for BOTH gamma=1.5 AND gamma=0.5!
    for gamma in (1.5, 0.5, 0.0):
        fn = AsymmetricFocalHuberLoss(gamma=gamma, from_logits=False)
        p = torch.tensor([0.4, 0.0, 0.8], dtype=torch.float32, requires_grad=True)
        y = torch.tensor([0.4, 0.0, 0.2], dtype=torch.float32)
        loss = fn(p, y)
        loss.backward()
        assert p.grad is not None
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for gamma={gamma}: {p.grad}"
        assert float(p.grad[0].item()) == 0.0
        assert float(p.grad[1].item()) == 0.0
        assert float(p.grad[2].item()) > 0.0  # p > y -> pushing p down has positive dL/dp

    # 2. Strict rejection of mismatched shapes (forbids v17's (B, 1) vs (B,) outer-product broadcasting!)
    fn_logits = AsymmetricFocalHuberLoss(from_logits=True)
    with pytest.raises(ValueError, match="Strict shape equality"):
        fn_logits(torch.zeros(4, 1), torch.zeros(4))
    with pytest.raises(ValueError, match="Strict shape equality"):
        fn_logits(torch.zeros(4), torch.zeros(4, 1))
    with pytest.raises(ValueError, match="2D inputs must have shape"):
        fn_logits(torch.zeros(4, 2), torch.zeros(4, 2))
    with pytest.raises(ValueError, match="Inputs must be 1D"):
        fn_logits(torch.zeros(2, 2, 1), torch.zeros(2, 2, 1))
    with pytest.raises(ValueError, match="Empty batch"):
        fn_logits(torch.zeros(0), torch.zeros(0))
    with pytest.raises(ValueError, match="Non-finite"):
        fn_logits(torch.tensor([0.1, float("nan")]), torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="Non-finite"):
        fn_logits(torch.tensor([0.1, 0.2]), torch.tensor([0.0, float("inf")]))
    with pytest.raises(ValueError, match="non-negative"):
        fn_logits(torch.tensor([0.1, 0.2]), torch.tensor([0.0, 1.0]), sample_weight=torch.tensor([-1.0, 1.0]))
    with pytest.raises(ValueError, match="sum must be > 0"):
        fn_logits(torch.tensor([0.1, 0.2]), torch.tensor([0.0, 1.0]), sample_weight=torch.tensor([0.0, 0.0]))

    # 3. AMP fp16 / bf16 forward & backward stability (loss always evaluated in float32!)
    logits_f32 = torch.tensor([-1.2, 0.0, 1.5, -0.3], dtype=torch.float32, requires_grad=True)
    targets_f32 = torch.tensor([0.9, 0.5, 0.1, 0.0], dtype=torch.float32)
    ref_loss = fn_logits(logits_f32, targets_f32)
    ref_loss.backward()
    ref_grad = logits_f32.grad.detach().clone()

    logits_f16 = logits_f32.detach().to(torch.float16).requires_grad_(True)
    expected_from_f16_in_f32 = fn_logits(logits_f16.detach().float(), targets_f32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        amp_loss = fn_logits(logits_f16, targets_f32)
    assert amp_loss.dtype == torch.float32
    assert torch.isfinite(amp_loss)
    # Exact 0.0 match against explicit float32 evaluation proves autocast was genuinely disabled inside loss!
    assert float(amp_loss.item()) == float(expected_from_f16_in_f32.item())
    assert float(amp_loss.item()) == pytest.approx(float(ref_loss.item()), rel=2e-3, abs=2e-4)
    amp_loss.backward()
    assert logits_f16.grad is not None and torch.isfinite(logits_f16.grad).all()
    assert torch.allclose(logits_f16.grad.float(), ref_grad, rtol=5e-3, atol=5e-4)


def test_end_to_end_mini_training_loop_decreases_loss_with_finite_grads() -> None:
    """Fast 15-step synthetic CPU loop verifying model + loss + Adam optimizer converge cleanly."""
    torch.manual_seed(42)
    cfg = CNNBiLSTMConfig(n_bands=5, n_channels=6)
    model = CNNBiLSTMEntropyModel(cfg)
    loss_fn = AsymmetricFocalHuberLoss(delta=0.5, gamma=1.5, alpha_fn=3.0, alpha_fp=1.0, from_logits=True)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    # Tiny separable synthetic batch (B=8, T=128) -> executes in < 0.5s on CPU!
    x_pos = torch.randn(4, 5, 6, 128) + 1.2
    x_neg = torch.randn(4, 5, 6, 128) - 1.2
    x_temp = torch.cat([x_pos, x_neg], dim=0)
    e_pos = torch.randn(4, 18) + 1.0
    e_neg = torch.randn(4, 18) - 1.0
    x_ent = torch.cat([e_pos, e_neg], dim=0)
    y = torch.tensor([0.9, 0.85, 0.8, 0.75, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    model.train()
    losses: list[float] = []
    for _step in range(15):
        opt.zero_grad(set_to_none=True)
        out = model(x_temp, x_ent)
        loss = loss_fn(out.logits, y)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing gradient on parameter '{name}'"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on parameter '{name}'"
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Expected loss to drop substantially, got {losses[0]:.4f} -> {losses[-1]:.4f}"
