from __future__ import annotations
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

FEATURE_NAMES: Tuple[str, ...] = (
    "is_first_in_rally",
    "rally_pos_norm",
    "is_overhead",
    "from_net_m",
    "to_net_m",
    "from_center_m",
    "to_center_m",
    "dx_abs_m",
    "dy_abs_m",
    "dist_m",
    "flight_sec",
    "avg_speed_mps",
    "net_delta_m",
    "aspect_dx_dy",
    "is_cross_court",
    "has_opp_pos",
    "hitter_net_m",
    "hitter_reach_m",
    "opp_net_m",
    "opp_to_landing_m",
    "opp_depth_minus_to_m",
    "prev_has_shot",
    "prev_is_overhead",
    "prev_from_net_m",
    "prev_flight_sec",
    "prev_avg_speed_mps",
)

SHOT_CLASSES: Tuple[str, ...] = ("Clear", "Drive", "Drop", "Lift", "Net", "Serve", "Smash")

DEFAULT_MODEL_FILENAME = "shot_classifier_v1.joblib"
DEFAULT_SEQ_MODEL_FILENAME = "shot_seq_net_v1.pt"

_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def extract_shot_features(
    from_m: Tuple[float, float],
    to_m: Tuple[float, float],
    flight_sec: float,
    is_overhead: bool,
    court_width_m: float = 6.1,
    court_length_m: float = 13.4,
    prev_from_m: Optional[Tuple[float, float]] = None,
    prev_to_m: Optional[Tuple[float, float]] = None,
    prev_flight_sec: Optional[float] = None,
    prev_is_overhead: Optional[bool] = None,
    is_first_in_rally: bool = False,
    shot_index_in_rally: int = 1,
    hitter_m: Optional[Tuple[float, float]] = None,
    opp_m: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Build a symmetric, leak-free 26D BWF kinematic + spatial context feature vector."""
    half_w = court_width_m * 0.5
    net_y = court_length_m * 0.5

    fx, fy = float(from_m[0]), float(from_m[1])
    tx, ty = float(to_m[0]), float(to_m[1])
    from_net_m = abs(fy - net_y)
    to_net_m = abs(ty - net_y)
    from_center_m = abs(fx - half_w)
    to_center_m = abs(tx - half_w)
    dx_abs_m = abs(tx - fx)
    dy_abs_m = abs(ty - fy)
    dist_m = math.hypot(dx_abs_m, dy_abs_m)
    dt = max(0.05, float(flight_sec))
    avg_speed_mps = dist_m / dt
    net_delta_m = to_net_m - from_net_m
    aspect_dx_dy = dx_abs_m / max(0.1, dy_abs_m)
    is_cross_court = 1.0 if (fx - half_w) * (tx - half_w) < 0.0 else 0.0

    hx, hy = (float(hitter_m[0]), float(hitter_m[1])) if hitter_m is not None else (fx, fy)
    hitter_net_m = abs(hy - net_y)
    hitter_reach_m = math.hypot(hx - fx, hy - fy)

    if opp_m is not None:
        ox, oy = float(opp_m[0]), float(opp_m[1])
        has_opp_pos = 1.0
        opp_net_m = abs(oy - net_y)
        opp_to_landing_m = math.hypot(ox - tx, oy - ty)
        opp_depth_minus_to_m = opp_net_m - to_net_m
    else:
        has_opp_pos = 0.0
        opp_net_m = 3.2
        opp_to_landing_m = 1.5
        opp_depth_minus_to_m = 0.0

    if prev_from_m is not None and prev_to_m is not None and prev_flight_sec is not None and prev_flight_sec > 0:
        p_fx, p_fy = float(prev_from_m[0]), float(prev_from_m[1])
        p_tx, p_ty = float(prev_to_m[0]), float(prev_to_m[1])
        p_dist = math.hypot(p_tx - p_fx, p_ty - p_fy)
        p_dt = max(0.05, float(prev_flight_sec))
        prev_has = 1.0
        prev_oh = 1.0 if prev_is_overhead else 0.0
        prev_fn = abs(p_fy - net_y)
        prev_fs = p_dt
        prev_spd = p_dist / p_dt
    else:
        prev_has = 0.0
        prev_oh = -1.0
        prev_fn = -1.0
        prev_fs = -1.0
        prev_spd = -1.0

    return np.array(
        [
            1.0 if is_first_in_rally else 0.0,
            min(1.0, max(0.0, float(shot_index_in_rally) / 12.0)),
            1.0 if is_overhead else 0.0,
            from_net_m,
            to_net_m,
            from_center_m,
            to_center_m,
            dx_abs_m,
            dy_abs_m,
            dist_m,
            dt,
            avg_speed_mps,
            net_delta_m,
            aspect_dx_dy,
            is_cross_court,
            has_opp_pos,
            hitter_net_m,
            hitter_reach_m,
            opp_net_m,
            opp_to_landing_m,
            opp_depth_minus_to_m,
            prev_has,
            prev_oh,
            prev_fn,
            prev_fs,
            prev_spd,
        ],
        dtype=np.float32,
    )


def build_shot_seq_net(
    in_dim: int = len(FEATURE_NAMES),
    hidden_dim: int = 96,
    num_classes: int = len(SHOT_CLASSES),
    dropout: float = 0.15,
) -> Any:
    """Build PyTorch ShotSeqNet (2-layer BiGRU + residual MLP head) with embedded feature scaling."""
    from ai_core.players import _ensure_torch_numpy_bridge

    _ensure_torch_numpy_bridge()
    import torch
    import torch.nn as nn

    class ShotSeqNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_dim = in_dim
            self.hidden_dim = hidden_dim
            self.num_classes = num_classes
            self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
            self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
            self.step_enc = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            fused_dim = hidden_dim * 3
            self.head = nn.Sequential(
                nn.LayerNorm(fused_dim),
                nn.Linear(fused_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
            x_norm = (x - self.feat_mean) / torch.clamp(self.feat_std, min=1e-4)
            h_step = self.step_enc(x_norm)
            if lengths is not None:
                packed = nn.utils.rnn.pack_padded_sequence(
                    h_step, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.gru(packed)
                h_gru, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=x.size(1)
                )
            else:
                h_gru, _ = self.gru(h_step)
            return self.head(torch.cat([h_step, h_gru], dim=-1))

    return ShotSeqNet()


def default_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_MODEL_FILENAME


def default_seq_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_SEQ_MODEL_FILENAME


def _load_seq_bundle(seq_path: pathlib.Path) -> Dict[str, Any]:
    from ai_core.players import _ensure_torch_numpy_bridge

    _ensure_torch_numpy_bridge()
    import torch

    try:
        ckpt = torch.load(str(seq_path), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Tệp mô hình chuỗi cú đánh không hợp lệ: {seq_path} ({exc})") from exc
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "classes" not in ckpt:
        raise ValueError(f"Tệp mô hình chuỗi cú đánh thiếu khóa bắt buộc: {seq_path}")
    in_dim = int(ckpt.get("in_dim", len(FEATURE_NAMES)))
    hidden_dim = int(ckpt.get("hidden_dim", 96))
    classes = list(ckpt["classes"])
    arch = str(ckpt.get("arch", "bigru"))
    if arch == "v3_bigru_attn":
        seq_model = build_v3_shot_seq_net(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=len(classes))
    else:
        seq_model = build_shot_seq_net(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=len(classes))
    seq_model.load_state_dict(ckpt["state_dict"], strict=True)
    seq_model.eval()
    return {
        "seq_model": seq_model,
        "classes": classes,
        "feature_names": list(ckpt.get("feature_names", FEATURE_NAMES)),
        "in_dim": in_dim,
        "ensemble_seq_weight": float(ckpt.get("ensemble_seq_weight", 0.65)),
        "seq_temperature": float(ckpt.get("temperature", 1.0)),
        "model_name": str(ckpt.get("model_name", "ShotSeqNet")),
    }


def load_shot_classifier(model_path: Optional[pathlib.Path] = None) -> Optional[Dict[str, Any]]:
    """Load Tier 2 ML shot classifier (ShotSeqNet BiGRU + HistGradientBoosting ensemble when available)."""
    path = pathlib.Path(model_path) if model_path else default_model_path()
    seq_path = path if path.suffix == ".pt" else (path.parent / DEFAULT_SEQ_MODEL_FILENAME)
    tab_path = None if path.suffix == ".pt" else path

    has_tab = tab_path is not None and tab_path.exists()
    has_seq = seq_path.exists()
    if not has_tab and not has_seq:
        return None

    tab_mtime = tab_path.stat().st_mtime_ns if has_tab and tab_path is not None else 0
    seq_mtime = seq_path.stat().st_mtime_ns if has_seq else 0
    cache_key = f"{tab_path.resolve() if tab_path else ''}:{tab_mtime}|{seq_path.resolve()}:{seq_mtime}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    bundle: Dict[str, Any] = {}
    if has_tab and tab_path is not None:
        import joblib

        try:
            loaded_tab = joblib.load(str(tab_path))
        except Exception as exc:
            raise ValueError(f"Tệp mô hình cú đánh không hợp lệ: {tab_path} ({exc})") from exc
        if not isinstance(loaded_tab, dict) or "model" not in loaded_tab or "classes" not in loaded_tab:
            raise ValueError(f"Tệp mô hình cú đánh không hợp lệ: {tab_path}")
        bundle.update(loaded_tab)

    if has_seq:
        seq_bundle = _load_seq_bundle(seq_path)
        if not bundle:
            bundle = seq_bundle
        elif list(bundle["classes"]) == list(seq_bundle["classes"]):
            tab_fnames = list(bundle.get("feature_names", FEATURE_NAMES))
            seq_fnames = list(seq_bundle.get("feature_names", FEATURE_NAMES))
            if tab_fnames == seq_fnames:
                bundle["seq_model"] = seq_bundle["seq_model"]
                bundle["ensemble_seq_weight"] = seq_bundle["ensemble_seq_weight"]
                bundle["model_name"] = f"ShotSeqNet+{bundle.get('model_name', 'HGB')}"
        else:
            # Prefer newer 7-class ShotSeqNet if sibling joblib belongs to an older class layout
            bundle = seq_bundle

    _MODEL_CACHE[cache_key] = bundle
    return bundle


def _adapt_features_for_bundle(bundle: Dict[str, Any], features: np.ndarray) -> np.ndarray:
    """Slice 26D features cleanly if an older 18D bundle is loaded directly."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    expected = len(bundle.get("feature_names", FEATURE_NAMES))
    if arr.shape[1] == expected:
        return arr
    if expected == 18 and arr.shape[1] == len(FEATURE_NAMES):
        idx_map = [FEATURE_NAMES.index(n) for n in (
            "is_overhead", "from_net_m", "to_net_m", "from_center_m", "to_center_m",
            "dx_abs_m", "dy_abs_m", "dist_m", "flight_sec", "avg_speed_mps",
            "net_delta_m", "is_cross_court", "prev_has_shot", "prev_is_overhead",
            "prev_from_net_m", "prev_flight_sec", "prev_avg_speed_mps",
        )]
        # Recompute aspect_dx_dy at position 11 matching legacy 18D order
        legacy_cols = [arr[:, i] for i in idx_map[:11]]
        aspect = arr[:, FEATURE_NAMES.index("aspect_dx_dy")]
        legacy_cols.append(aspect)
        legacy_cols.extend([arr[:, i] for i in idx_map[11:]])
        return np.stack(legacy_cols, axis=1).astype(np.float32)
    raise ValueError(f"Feature dimension mismatch: got {arr.shape[1]}, expected {expected}")


def _compute_probs(bundle: Dict[str, Any], seq_features: np.ndarray) -> np.ndarray:
    classes: List[str] = list(bundle["classes"])
    X = _adapt_features_for_bundle(bundle, seq_features)
    n_seq = X.shape[0]
    p_seq: Optional[np.ndarray] = None
    p_tab: Optional[np.ndarray] = None

    seq_model = bundle.get("seq_model")
    if seq_model is not None:
        from ai_core.players import _ensure_torch_numpy_bridge

        _ensure_torch_numpy_bridge()
        import torch

        with torch.inference_mode():
            t_in = torch.from_numpy(X).unsqueeze(0)
            temp = max(0.1, float(bundle.get("seq_temperature", 1.0)))
            logits = seq_model(t_in)[0] / temp
            p_seq = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

    tab_model = bundle.get("model")
    if tab_model is not None:
        if hasattr(tab_model, "predict_proba"):
            p_tab = np.asarray(tab_model.predict_proba(X), dtype=np.float64)
        else:
            preds = tab_model.predict(X)
            p_tab = np.zeros((n_seq, len(classes)), dtype=np.float64)
            for t_i, pred in enumerate(preds):
                cls_idx = int(pred) if isinstance(pred, (int, np.integer)) else classes.index(str(pred))
                p_tab[t_i, cls_idx] = 1.0

    if p_seq is not None and p_tab is not None:
        w = float(bundle.get("ensemble_seq_weight", 0.65))
        return w * p_seq + (1.0 - w) * p_tab
    if p_seq is not None:
        return p_seq
    if p_tab is not None:
        return p_tab
    raise ValueError("Shot classifier bundle contains neither seq_model nor tabular model.")


def _apply_serve_mask(probs_row: np.ndarray, classes: List[str], allow_serve: bool) -> Tuple[str, float]:
    p = probs_row.copy()
    if not allow_serve and "Serve" in classes:
        p[classes.index("Serve")] = 0.0
    total = float(np.sum(p))
    if total > 1e-9:
        p /= total
    best_idx = int(np.argmax(p))
    return classes[best_idx], round(float(p[best_idx]), 3)


def predict_rally_shots_ml(
    bundle: Dict[str, Any],
    seq_features: np.ndarray,
    allow_serve_mask: Optional[List[bool]] = None,
) -> List[Tuple[str, float]]:
    """Predict shot types across an entire rally sequence using BiGRU temporal context + HGB ensemble."""
    arr = np.asarray(seq_features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return []
    classes: List[str] = list(bundle["classes"])
    probs = _compute_probs(bundle, arr)
    results: List[Tuple[str, float]] = []
    for t in range(arr.shape[0]):
        allow_srv = bool(allow_serve_mask[t]) if (allow_serve_mask is not None and t < len(allow_serve_mask)) else False
        results.append(_apply_serve_mask(probs[t], classes, allow_srv))
    return results


def predict_shot_type_ml(
    bundle: Dict[str, Any],
    features: np.ndarray,
    allow_serve: bool = False,
) -> Tuple[str, float]:
    """Predict shot type and class probability for a single shot from a loaded Tier 2 bundle."""
    return predict_rally_shots_ml(bundle, features, allow_serve_mask=[allow_serve])[0]


# =====================================================================
# Multi-view (28D dimensionless, camera-invariant) shot classifier v2
# =====================================================================

MULTIVIEW_FEATURE_NAMES: Tuple[str, ...] = (
    "is_first_in_rally",
    "rally_pos_norm",
    "is_overhead",
    "cam_abs_ux",
    "cam_abs_uy",
    "cam_bh_ratio",
    "flight_sec",
    "chord_dist_bh",
    "du_along_axis_bh",
    "dv_cross_axis_bh",
    "avg_speed_bh_ps",
    "launch_speed_bh_ps",
    "end_speed_bh_ps",
    "speed_decay_ratio",
    "launch_dy_bh_ps",
    "chord_dy_bh",
    "peak_rise_bh",
    "apex_t_frac",
    "strike_height_bh",
    "receive_height_bh",
    "hitter_net_dist_bh",
    "landing_net_dist_bh",
    "opp_net_dist_bh",
    "opp_move_bh",
    "prev_has_shot",
    "prev_is_overhead",
    "prev_flight_sec",
    "prev_peak_rise_bh",
)

DEFAULT_MV_MODEL_FILENAME = "shot_multiview_hgb_v2.joblib"
DEFAULT_MV_SEQ_FILENAME = "shot_multiview_seq_v2.pt"


def default_multiview_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_MV_MODEL_FILENAME


def default_multiview_seq_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_MV_SEQ_FILENAME


def extract_multiview_shot_features(
    start_px: Tuple[float, float],
    end_px: Tuple[float, float],
    flight_sec: float,
    is_overhead: bool,
    hitter_foot_px: Optional[Tuple[float, float]],
    hitter_bh: float,
    opp_foot_px: Optional[Tuple[float, float]],
    opp_bh: float,
    next_hitter_foot_px: Optional[Tuple[float, float]],
    play_axis: Any,
    launch_speed_px_30: float,
    end_speed_px_30: float,
    launch_dy_px_30: float,
    chord_rise_px: float,
    apex_t_frac: float,
    fps: float = 30.0,
    is_first_in_rally: bool = False,
    shot_index_in_rally: int = 1,
    prev_is_overhead: Optional[bool] = None,
    prev_flight_sec: Optional[float] = None,
    prev_peak_rise_bh: Optional[float] = None,
    prev_launch_speed_bh: Optional[float] = None,
) -> np.ndarray:
    """Build 28D dimensionless view-invariant features shared across rear, oblique, and side cameras."""
    _ = fps
    _ = prev_launch_speed_bh
    h_bh = max(45.0, float(hitter_bh))
    o_bh = max(45.0, float(opp_bh))
    mean_bh = max(45.0, 0.5 * (h_bh + o_bh))

    sx0, sy0 = float(start_px[0]), float(start_px[1])
    sx1, sy1 = float(end_px[0]), float(end_px[1])
    dx = sx1 - sx0
    dy = sy1 - sy0
    chord_dist_px = math.hypot(dx, dy)

    ux, uy = float(play_axis.u_x), float(play_axis.u_y)
    # Orient play axis so outgoing shot direction always projects positively along +u_shot
    if (dx * ux + dy * uy) < 0.0:
        u_sx, u_sy = -ux, -uy
    else:
        u_sx, u_sy = ux, uy
    du_along = (dx * u_sx + dy * u_sy) / mean_bh
    dv_cross = abs(-dx * u_sy + dy * u_sx) / mean_bh

    dt = max(0.05, float(flight_sec))
    chord_dist_bh = chord_dist_px / mean_bh
    avg_speed_bh_ps = chord_dist_bh / dt
    launch_speed_bh_ps = (max(0.0, float(launch_speed_px_30)) * 30.0) / mean_bh
    end_speed_bh_ps = (max(0.0, float(end_speed_px_30)) * 30.0) / mean_bh
    speed_decay_ratio = end_speed_bh_ps / max(0.25, launch_speed_bh_ps)
    launch_dy_bh_ps = (float(launch_dy_px_30) * 30.0) / mean_bh
    chord_dy_bh = dy / mean_bh
    peak_rise_bh = max(0.0, float(chord_rise_px)) / mean_bh
    apex_t = max(0.0, min(1.0, float(apex_t_frac)))

    if hitter_foot_px is not None:
        hfx, hfy = float(hitter_foot_px[0]), float(hitter_foot_px[1])
        strike_h_bh = (hfy - sy0) / h_bh
        hitter_net_bh = abs((hfx - float(play_axis.net_x)) * ux + (hfy - float(play_axis.net_y)) * uy) / h_bh
    else:
        strike_h_bh = 1.25 if is_overhead else 0.55
        hitter_net_bh = abs((sx0 - float(play_axis.net_x)) * ux + (sy0 - float(play_axis.net_y)) * uy) / h_bh

    recv_px = next_hitter_foot_px if next_hitter_foot_px is not None else opp_foot_px
    if recv_px is not None:
        rfx, rfy = float(recv_px[0]), float(recv_px[1])
        recv_h_bh = (rfy - sy1) / o_bh
        landing_net_bh = abs((rfx - float(play_axis.net_x)) * ux + (rfy - float(play_axis.net_y)) * uy) / o_bh
    else:
        recv_h_bh = 0.70
        landing_net_bh = abs((sx1 - float(play_axis.net_x)) * ux + (sy1 - float(play_axis.net_y)) * uy) / o_bh

    if opp_foot_px is not None:
        ofx, ofy = float(opp_foot_px[0]), float(opp_foot_px[1])
        opp_net_bh = abs((ofx - float(play_axis.net_x)) * ux + (ofy - float(play_axis.net_y)) * uy) / o_bh
        opp_move_bh = (math.hypot(float(recv_px[0]) - ofx, float(recv_px[1]) - ofy) / o_bh) if recv_px is not None else 0.0
    else:
        opp_net_bh = 1.6
        opp_move_bh = 0.0

    if prev_flight_sec is not None and prev_flight_sec > 0.0:
        p_has = 1.0
        p_oh = 1.0 if prev_is_overhead else 0.0
        p_fs = float(prev_flight_sec)
        p_rise = float(prev_peak_rise_bh) if prev_peak_rise_bh is not None else 0.0
    else:
        p_has = 0.0
        p_oh = -1.0
        p_fs = -1.0
        p_rise = -1.0

    return np.array(
        [
            1.0 if is_first_in_rally else 0.0,
            min(1.0, max(0.0, float(shot_index_in_rally) / 12.0)),
            1.0 if is_overhead else 0.0,
            abs(ux),
            abs(uy),
            min(h_bh, o_bh) / max(45.0, max(h_bh, o_bh)),
            dt,
            chord_dist_bh,
            du_along,
            dv_cross,
            avg_speed_bh_ps,
            launch_speed_bh_ps,
            end_speed_bh_ps,
            min(4.0, speed_decay_ratio),
            launch_dy_bh_ps,
            chord_dy_bh,
            peak_rise_bh,
            apex_t,
            strike_h_bh,
            recv_h_bh,
            hitter_net_bh,
            landing_net_bh,
            opp_net_bh,
            opp_move_bh,
            p_has,
            p_oh,
            p_fs,
            p_rise,
        ],
        dtype=np.float32,
    )


def load_multiview_shot_classifier(model_path: Optional[pathlib.Path] = None) -> Optional[Dict[str, Any]]:
    """Load Version 2 multi-view shot classifier (MultiViewShotSeqNet BiGRU + MultiViewHGB)."""
    path = pathlib.Path(model_path) if model_path else default_multiview_model_path()
    seq_path = path if path.suffix == ".pt" else (path.parent / DEFAULT_MV_SEQ_FILENAME)
    tab_path = None if path.suffix == ".pt" else path

    has_tab = tab_path is not None and tab_path.exists()
    has_seq = seq_path.exists()
    if not has_tab and not has_seq:
        return None

    tab_mtime = tab_path.stat().st_mtime_ns if has_tab and tab_path is not None else 0
    seq_mtime = seq_path.stat().st_mtime_ns if has_seq else 0
    cache_key = f"mv:{tab_path.resolve() if tab_path else ''}:{tab_mtime}|{seq_path.resolve()}:{seq_mtime}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    bundle: Dict[str, Any] = {}
    if has_tab and tab_path is not None:
        import joblib

        try:
            loaded_tab = joblib.load(str(tab_path))
        except Exception as exc:
            raise ValueError(f"Tệp mô hình cú đánh đa góc không hợp lệ: {tab_path} ({exc})") from exc
        if not isinstance(loaded_tab, dict) or "model" not in loaded_tab or "classes" not in loaded_tab:
            raise ValueError(f"Tệp mô hình cú đánh đa góc không hợp lệ: {tab_path}")
        bundle.update(loaded_tab)

    if has_seq:
        seq_bundle = _load_seq_bundle(seq_path)
        if not bundle:
            bundle = seq_bundle
        elif list(bundle["classes"]) == list(seq_bundle["classes"]):
            bundle["seq_model"] = seq_bundle["seq_model"]
            bundle["ensemble_seq_weight"] = seq_bundle["ensemble_seq_weight"]
            bundle["model_name"] = f"MultiViewShotSeqNet+{bundle.get('model_name', 'HGB_v2')}"

    _MODEL_CACHE[cache_key] = bundle
    return bundle


# =====================================================================
# Version 3 unified fused shot classifier (50D = 28D multiview + has_court_m + 21D court_m)
# =====================================================================

_V3_COURT_M_KEYS: Tuple[str, ...] = (
    "from_net_m",
    "to_net_m",
    "from_center_m",
    "to_center_m",
    "dx_abs_m",
    "dy_abs_m",
    "dist_m",
    "avg_speed_mps",
    "net_delta_m",
    "aspect_dx_dy",
    "is_cross_court",
    "has_opp_pos",
    "hitter_net_m",
    "hitter_reach_m",
    "opp_net_m",
    "opp_to_landing_m",
    "opp_depth_minus_to_m",
    "prev_from_net_m",
    "prev_avg_speed_mps",
    "from_to_net_ratio",
    "speed_vs_prev_ratio",
)

V3_SHOT_FEATURE_NAMES: Tuple[str, ...] = MULTIVIEW_FEATURE_NAMES + ("has_court_m",) + _V3_COURT_M_KEYS
DEFAULT_V3_HGB_FILENAME = "shot_v3_hgb.joblib"
DEFAULT_V3_SEQ_FILENAME = "shot_v3_seq.pt"


def default_v3_shot_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_V3_HGB_FILENAME


def default_v3_shot_seq_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_V3_SEQ_FILENAME


def extract_v3_shot_features(
    *,
    start_px: Tuple[float, float],
    end_px: Tuple[float, float],
    flight_sec: float,
    is_overhead: bool,
    hitter_foot_px: Optional[Tuple[float, float]],
    hitter_bh: float,
    opp_foot_px: Optional[Tuple[float, float]],
    opp_bh: float,
    next_hitter_foot_px: Optional[Tuple[float, float]],
    play_axis: Any,
    launch_speed_px_30: float,
    end_speed_px_30: float,
    launch_dy_px_30: float,
    chord_rise_px: float,
    apex_t_frac: float,
    fps: float = 30.0,
    is_first_in_rally: bool = False,
    shot_index_in_rally: int = 1,
    prev_is_overhead: Optional[bool] = None,
    prev_flight_sec: Optional[float] = None,
    prev_peak_rise_bh: Optional[float] = None,
    from_m: Optional[Tuple[float, float]] = None,
    to_m: Optional[Tuple[float, float]] = None,
    hitter_m: Optional[Tuple[float, float]] = None,
    opp_m: Optional[Tuple[float, float]] = None,
    prev_from_m: Optional[Tuple[float, float]] = None,
    prev_to_m: Optional[Tuple[float, float]] = None,
    court_width_m: float = 6.1,
    court_length_m: float = 13.4,
) -> np.ndarray:
    """Build 50D fused multi-view + optional court-meter feature vector (zero-masked when court is absent)."""
    mv_vec = extract_multiview_shot_features(
        start_px=start_px,
        end_px=end_px,
        flight_sec=flight_sec,
        is_overhead=is_overhead,
        hitter_foot_px=hitter_foot_px,
        hitter_bh=hitter_bh,
        opp_foot_px=opp_foot_px,
        opp_bh=opp_bh,
        next_hitter_foot_px=next_hitter_foot_px,
        play_axis=play_axis,
        launch_speed_px_30=launch_speed_px_30,
        end_speed_px_30=end_speed_px_30,
        launch_dy_px_30=launch_dy_px_30,
        chord_rise_px=chord_rise_px,
        apex_t_frac=apex_t_frac,
        fps=fps,
        is_first_in_rally=is_first_in_rally,
        shot_index_in_rally=shot_index_in_rally,
        prev_is_overhead=prev_is_overhead,
        prev_flight_sec=prev_flight_sec,
        prev_peak_rise_bh=prev_peak_rise_bh,
    )
    if from_m is None or to_m is None:
        return np.concatenate([mv_vec, np.zeros(1 + len(_V3_COURT_M_KEYS), dtype=np.float32)], axis=0)

    c_vec = extract_shot_features(
        from_m=from_m,
        to_m=to_m,
        flight_sec=flight_sec,
        is_overhead=is_overhead,
        court_width_m=court_width_m,
        court_length_m=court_length_m,
        prev_from_m=prev_from_m,
        prev_to_m=prev_to_m,
        prev_flight_sec=prev_flight_sec,
        prev_is_overhead=prev_is_overhead,
        is_first_in_rally=is_first_in_rally,
        shot_index_in_rally=shot_index_in_rally,
        hitter_m=hitter_m,
        opp_m=opp_m,
    )
    # Indices in 26D FEATURE_NAMES matching _V3_COURT_M_KEYS[:19]
    idx_pick = (3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 25)
    c_sel = c_vec[list(idx_pick)]
    from_net_m = float(c_vec[3])
    to_net_m = float(c_vec[4])
    avg_spd = float(c_vec[11])
    prev_spd = float(c_vec[25])
    extra = np.array(
        [
            from_net_m / max(0.35, to_net_m),
            (avg_spd / max(0.5, prev_spd)) if prev_spd > 0.1 else 1.0,
        ],
        dtype=np.float32,
    )
    has_flag = np.array([1.0], dtype=np.float32)
    return np.concatenate([mv_vec, has_flag, c_sel, extra], axis=0).astype(np.float32)


def build_v3_shot_seq_net(
    in_dim: int = len(V3_SHOT_FEATURE_NAMES),
    hidden_dim: int = 128,
    num_classes: int = len(SHOT_CLASSES),
    dropout: float = 0.25,
) -> Any:
    """Build ShotSeqNetV3: LayerNorm -> Linear -> 2-layer BiGRU -> Residual Self-Attention -> MLP head."""
    from ai_core.players import _ensure_torch_numpy_bridge

    _ensure_torch_numpy_bridge()
    import torch
    import torch.nn as nn

    class ShotSeqNetV3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_dim = in_dim
            self.hidden_dim = hidden_dim
            self.num_classes = num_classes
            self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
            self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
            self.input_norm = nn.LayerNorm(in_dim)
            self.step_enc = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            bi_dim = hidden_dim * 2
            self.attn = nn.MultiheadAttention(bi_dim, num_heads=4, dropout=0.15, batch_first=True)
            self.attn_norm = nn.LayerNorm(bi_dim)
            fused_dim = hidden_dim * 3
            self.head = nn.Sequential(
                nn.LayerNorm(fused_dim),
                nn.Linear(fused_dim, 160),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(160, num_classes),
            )

        def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
            x_norm = self.input_norm((x - self.feat_mean) / torch.clamp(self.feat_std, min=1e-4))
            h_step = self.step_enc(x_norm)
            pad_mask: Optional[torch.Tensor] = None
            if lengths is not None:
                max_t = x.size(1)
                idx = torch.arange(max_t, device=x.device).unsqueeze(0)
                pad_mask = idx >= lengths.to(x.device).unsqueeze(1)
                packed = nn.utils.rnn.pack_padded_sequence(
                    h_step, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.gru(packed)
                h_gru, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=max_t
                )
            else:
                h_gru, _ = self.gru(h_step)
            h_attn, _ = self.attn(h_gru, h_gru, h_gru, key_padding_mask=pad_mask, need_weights=False)
            h_ctx = self.attn_norm(h_gru + h_attn)
            return self.head(torch.cat([h_step, h_ctx], dim=-1))

    return ShotSeqNetV3()


def load_v3_shot_classifier(model_path: Optional[pathlib.Path] = None) -> Optional[Dict[str, Any]]:
    """Load Version 3 unified fused shot classifier (ShotSeqNetV3 + V3 HGB ensemble)."""
    path = pathlib.Path(model_path) if model_path else default_v3_shot_model_path()
    seq_path = path if path.suffix == ".pt" else (path.parent / DEFAULT_V3_SEQ_FILENAME)
    tab_path = None if path.suffix == ".pt" else path

    has_tab = tab_path is not None and tab_path.exists()
    has_seq = seq_path.exists()
    if not has_tab and not has_seq:
        return None

    tab_mtime = tab_path.stat().st_mtime_ns if has_tab and tab_path is not None else 0
    seq_mtime = seq_path.stat().st_mtime_ns if has_seq else 0
    cache_key = f"v3:{tab_path.resolve() if tab_path else ''}:{tab_mtime}|{seq_path.resolve()}:{seq_mtime}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    bundle: Dict[str, Any] = {}
    if has_tab and tab_path is not None:
        import joblib

        try:
            loaded_tab = joblib.load(str(tab_path))
        except Exception as exc:
            raise ValueError(f"Tệp mô hình cú đánh V3 không hợp lệ: {tab_path} ({exc})") from exc
        if not isinstance(loaded_tab, dict) or "model" not in loaded_tab or "classes" not in loaded_tab:
            raise ValueError(f"Tệp mô hình cú đánh V3 không hợp lệ: {tab_path}")
        bundle.update(loaded_tab)

    if has_seq:
        seq_bundle = _load_seq_bundle(seq_path)
        if not bundle:
            bundle = seq_bundle
        elif list(bundle["classes"]) == list(seq_bundle["classes"]):
            bundle["seq_model"] = seq_bundle["seq_model"]
            bundle["ensemble_seq_weight"] = seq_bundle["ensemble_seq_weight"]
            bundle["seq_temperature"] = seq_bundle["seq_temperature"]
            bundle["model_name"] = f"ShotSeqNetV3+{bundle.get('model_name', 'HGB_v3')}"

    _MODEL_CACHE[cache_key] = bundle
    return bundle
