from __future__ import annotations
import math
import pathlib
from typing import Any, Dict, Optional, Tuple
import numpy as np

MOTION_IN_DIM = 10
DEFAULT_MOTION_MODEL_FILENAME = "player_motion_net_v1.pt"
DEFAULT_V3_MOTION_FILENAME = "player_motion_v3.pt"
_MOTION_CACHE: Dict[str, Dict[str, Any]] = {}


def canonicalize_motion_inputs(
    prev_m: Tuple[float, float],
    vel_mps: Optional[Tuple[float, float]],
    dt_sec: float,
    court_width_m: float = 6.1,
    court_length_m: float = 13.4,
    target_m: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, float]:
    """Map near/far player state into canonical half-court coordinates invariant to side flip."""
    half_w = max(1.0, court_width_m * 0.5)
    net_y = max(1.0, court_length_m * 0.5)

    px, py = float(prev_m[0]), float(prev_m[1])
    side_sign = 1.0 if py >= net_y else -1.0
    # 180-degree court rotation maps both X and Y offsets by side_sign (preserves forehand/backhand chirality!)
    u_x = (side_sign * (px - half_w)) / half_w
    u_y = (side_sign * (py - net_y)) / net_y

    if vel_mps is not None:
        vx, vy = float(vel_mps[0]), float(vel_mps[1])
        vu_x = max(-3.0, min(3.0, (side_sign * vx) / half_w))
        vu_y = max(-3.0, min(3.0, (side_sign * vy) / net_y))
        has_vel = 1.0
    else:
        vu_x = 0.0
        vu_y = 0.0
        has_vel = 0.0

    dt_c = min(2.5, max(0.04, float(dt_sec)))
    dist_base = math.hypot(u_x, u_y - 0.50)

    if target_m is not None:
        tx, ty = float(target_m[0]), float(target_m[1])
        has_tgt = 1.0
        tu_x = (side_sign * (tx - half_w)) / half_w
        tu_y = (side_sign * (ty - net_y)) / net_y
    else:
        has_tgt = 0.0
        tu_x = 0.0
        tu_y = 0.50

    feats = np.array(
        [u_x, u_y, vu_x, vu_y, has_vel, dt_c, dist_base, has_tgt, tu_x, tu_y],
        dtype=np.float32,
    )
    return feats, side_sign


def build_player_motion_net(in_dim: int = MOTION_IN_DIM, hidden_dim: int = 64) -> Any:
    """Build PyTorch PlayerMotionNet (residual MLP predicting canonical displacement + log_sigma)."""
    from ai_core.players import _ensure_torch_numpy_bridge

    _ensure_torch_numpy_bridge()
    import torch
    import torch.nn as nn

    class PlayerMotionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_dim = in_dim
            self.hidden_dim = hidden_dim
            self.fc1 = nn.Linear(in_dim, hidden_dim)
            self.ln1 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.ln2 = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h1 = torch.nn.functional.silu(self.ln1(self.fc1(x)))
            h2 = torch.nn.functional.silu(self.ln2(self.fc2(h1)))
            raw = self.head(h1 + h2)
            # Smooth temporal gate ensures zero displacement as dt -> 0
            dt_gate = torch.tanh(torch.clamp(x[:, 5:6], min=0.0) / 0.35)
            du = raw[:, :2] * dt_gate
            log_sigma = torch.clamp(raw[:, 2:3], min=-3.0, max=1.5)
            return torch.cat([du, log_sigma], dim=-1)

    return PlayerMotionNet()


def default_motion_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_MOTION_MODEL_FILENAME


def default_v3_motion_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_V3_MOTION_FILENAME


def _extract_numpy_weights(state_dict: Dict[str, Any]) -> Dict[str, np.ndarray]:
    def _arr(key: str) -> np.ndarray:
        t = state_dict[key]
        return t.detach().cpu().numpy().astype(np.float64)

    return {
        "W1": _arr("fc1.weight"),
        "b1": _arr("fc1.bias"),
        "ln1_w": _arr("ln1.weight"),
        "ln1_b": _arr("ln1.bias"),
        "W2": _arr("fc2.weight"),
        "b2": _arr("fc2.bias"),
        "ln2_w": _arr("ln2.weight"),
        "ln2_b": _arr("ln2.bias"),
        "W3": _arr("head.weight"),
        "b3": _arr("head.bias"),
    }


def load_player_motion_model(
    model_path: Optional[pathlib.Path] = None,
    weights_dir: Optional[pathlib.Path] = None,
) -> Optional[Dict[str, Any]]:
    """Load trained PlayerMotionNet into a fast pure-NumPy inference bundle; raise loudly if corrupt."""
    if model_path is None:
        v3_path = default_v3_motion_model_path(weights_dir)
        path = v3_path if v3_path.exists() else default_motion_model_path(weights_dir)
    else:
        path = pathlib.Path(model_path)
    if not path.exists():
        return None
    cache_key = f"{path.resolve()}:{path.stat().st_mtime_ns}"
    if cache_key in _MOTION_CACHE:
        return _MOTION_CACHE[cache_key]

    from ai_core.players import _ensure_torch_numpy_bridge

    _ensure_torch_numpy_bridge()
    import torch

    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Tệp mô hình dự đoán di chuyển không hợp lệ: {path} ({exc})") from exc
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Tệp mô hình dự đoán di chuyển thiếu state_dict: {path}")

    required = ("fc1.weight", "fc1.bias", "ln1.weight", "ln1.bias", "fc2.weight", "fc2.bias", "ln2.weight", "ln2.bias", "head.weight", "head.bias")
    sd = ckpt["state_dict"]
    for k in required:
        if k not in sd:
            raise ValueError(f"Tệp mô hình dự đoán di chuyển thiếu trọng số {k}: {path}")

    bundle = {
        "weights": _extract_numpy_weights(sd),
        "model_name": str(ckpt.get("model_name", "PlayerMotionNet")),
        "dataset": str(ckpt.get("dataset", "")),
        "metrics": ckpt.get("metrics", {}),
    }
    _MOTION_CACHE[cache_key] = bundle
    return bundle


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = float(np.mean(x))
    var = float(np.mean((x - mu) ** 2))
    return ((x - mu) / math.sqrt(var + eps)) * w + b


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def predict_next_court_pos(
    bundle: Dict[str, Any],
    prev_m: Tuple[float, float],
    vel_mps: Optional[Tuple[float, float]],
    dt_sec: float,
    court_width_m: float = 6.1,
    court_length_m: float = 13.4,
    target_m: Optional[Tuple[float, float]] = None,
) -> Tuple[Tuple[float, float], float]:
    """Predict next (x_m, y_m) court coordinate and uncertainty sigma in pure NumPy (~3 us/call)."""
    half_w = max(1.0, court_width_m * 0.5)
    net_y = max(1.0, court_length_m * 0.5)
    feats, side_sign = canonicalize_motion_inputs(
        prev_m, vel_mps, dt_sec, court_width_m=court_width_m, court_length_m=court_length_m, target_m=target_m
    )
    x = feats.astype(np.float64)
    w = bundle["weights"]

    h1 = _silu(_layer_norm(w["W1"] @ x + w["b1"], w["ln1_w"], w["ln1_b"]))
    h2 = _silu(_layer_norm(w["W2"] @ h1 + w["b2"], w["ln2_w"], w["ln2_b"]))
    raw = w["W3"] @ (h1 + h2) + w["b3"]

    dt_gate = math.tanh(max(0.0, float(x[5])) / 0.35)
    du_x = float(raw[0]) * dt_gate
    du_y = float(raw[1]) * dt_gate
    log_sigma = max(-3.0, min(1.5, float(raw[2])))
    sigma_m = math.exp(log_sigma)

    pred_u_x = float(x[0]) + du_x
    pred_u_y = float(x[1]) + du_y
    pred_x = half_w + side_sign * pred_u_x * half_w
    pred_y = net_y + side_sign * pred_u_y * net_y
    return (pred_x, pred_y), sigma_m


DEFAULT_MV_MOTION_FILENAME = "player_motion_multiview_v2.pt"


def default_multiview_motion_model_path(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = pathlib.Path(weights_dir) if weights_dir else (root / "weights")
    return wdir / DEFAULT_MV_MOTION_FILENAME


def canonicalize_multiview_motion_px(
    prev_px: Tuple[float, float],
    vel_px_ps: Optional[Tuple[float, float]],
    dt_sec: float,
    bh_px: float,
    play_axis: Any,
    target_px: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """Map pixel player state onto canonical play-axis frame invariant to camera angle & 180-deg flip."""
    ux, uy = float(play_axis.u_x), float(play_axis.u_y)
    span_u = max(50.0, float(play_axis.half_span_px) * 2.0)
    span_v = max(50.0, float(bh_px) * 2.2)

    dx = float(prev_px[0]) - float(play_axis.net_x)
    dy = float(prev_px[1]) - float(play_axis.net_y)
    s_u = dx * ux + dy * uy
    s_v = -dx * uy + dy * ux
    side_sign = 1.0 if s_u >= 0.0 else -1.0

    # 180-degree rotation along play axis multiplies both (u, v) by side_sign
    c_u = (side_sign * s_u) / span_u
    c_v = (side_sign * s_v) / span_v

    if vel_px_ps is not None:
        vx, vy = float(vel_px_ps[0]), float(vel_px_ps[1])
        vu = max(-3.0, min(3.0, (side_sign * (vx * ux + vy * uy)) / span_u))
        vv = max(-3.0, min(3.0, (side_sign * (-vx * uy + vy * ux)) / span_v))
        has_vel = 1.0
    else:
        vu = 0.0
        vv = 0.0
        has_vel = 0.0

    dt_c = min(2.5, max(0.04, float(dt_sec)))
    dist_base = math.hypot(c_u - 0.50, c_v)

    if target_px is not None:
        tdx = float(target_px[0]) - float(play_axis.net_x)
        tdy = float(target_px[1]) - float(play_axis.net_y)
        tu = (side_sign * (tdx * ux + tdy * uy)) / span_u
        tv = (side_sign * (-tdx * uy + tdy * ux)) / span_v
        has_tgt = 1.0
    else:
        tu = 0.50
        tv = 0.0
        has_tgt = 0.0

    feats = np.array(
        [c_v, c_u, vv, vu, has_vel, dt_c, dist_base, has_tgt, tv, tu],
        dtype=np.float32,
    )
    return feats, side_sign, span_u, span_v


def load_multiview_player_motion_model(model_path: Optional[pathlib.Path] = None) -> Optional[Dict[str, Any]]:
    path = pathlib.Path(model_path) if model_path else default_multiview_motion_model_path()
    return load_player_motion_model(path)


def predict_next_px_pos(
    bundle: Dict[str, Any],
    prev_px: Tuple[float, float],
    vel_px_ps: Optional[Tuple[float, float]],
    dt_sec: float,
    bh_px: float,
    play_axis: Any,
    target_px: Optional[Tuple[float, float]] = None,
) -> Tuple[Tuple[float, float], float]:
    """Predict next (x_px, y_px) foot position across any camera angle in pure NumPy."""
    feats, side_sign, span_u, span_v = canonicalize_multiview_motion_px(
        prev_px, vel_px_ps, dt_sec, bh_px, play_axis, target_px=target_px
    )
    x = feats.astype(np.float64)
    w = bundle["weights"]

    h1 = _silu(_layer_norm(w["W1"] @ x + w["b1"], w["ln1_w"], w["ln1_b"]))
    h2 = _silu(_layer_norm(w["W2"] @ h1 + w["b2"], w["ln2_w"], w["ln2_b"]))
    raw = w["W3"] @ (h1 + h2) + w["b3"]

    dt_gate = math.tanh(max(0.0, float(x[5])) / 0.35)
    d_cv = float(raw[0]) * dt_gate
    d_cu = float(raw[1]) * dt_gate
    sigma = math.exp(max(-3.0, min(1.5, float(raw[2]))))

    pred_cv = float(x[0]) + d_cv
    pred_cu = float(x[1]) + d_cu
    s_u = side_sign * pred_cu * span_u
    s_v = side_sign * pred_cv * span_v
    ux, uy = float(play_axis.u_x), float(play_axis.u_y)
    pred_x = float(play_axis.net_x) + s_u * ux - s_v * uy
    pred_y = float(play_axis.net_y) + s_u * uy + s_v * ux
    return (pred_x, pred_y), sigma
