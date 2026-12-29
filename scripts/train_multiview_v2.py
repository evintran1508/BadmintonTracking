from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_sample_weight

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ai_core.multi_view import (
    CAMERA_FAMILIES,
    PlayAxisGeometry,
    build_pinhole_camera,
    estimate_play_axis,
    project_world_points,
    synthesize_3d_shuttle_points,
)
from ai_core.player_motion import (
    MOTION_IN_DIM,
    build_player_motion_net,
    canonicalize_multiview_motion_px,
)
from ai_core.shot_classifier import (
    MULTIVIEW_FEATURE_NAMES,
    SHOT_CLASSES,
    build_shot_seq_net,
    extract_multiview_shot_features,
)
from ai_core.shots import _classify_shot_type_uncalibrated
from scripts.train_shot_classifier import (
    SHUTTLESET_TO_SMASHLOG,
    _estimate_fps,
    _mask_probs_serve,
    _non_serve_metrics,
    _p2m,
    _safe_float,
    load_homography_map,
)


def _load_raw_shuttleset_rallies(dataset_dir: pathlib.Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load real human-annotated BWF rally stroke tuples in world court meters."""
    set_dir = dataset_dir / "set"
    h_map = load_homography_map(dataset_dir)
    class_to_idx = {c: i for i, c in enumerate(SHOT_CLASSES)}
    rallies: List[Dict[str, Any]] = []
    match_ids: set[str] = set()

    for match_dir in sorted(p for p in set_dir.iterdir() if p.is_dir()):
        H = h_map.get(match_dir.name)
        if H is None:
            continue
        for set_csv in sorted(match_dir.glob("set*.csv")):
            with set_csv.open(encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            fps = _estimate_fps(rows)
            grouped: Dict[str, List[Dict[str, str]]] = {}
            order: List[str] = []
            for row in rows:
                rid = (row.get("rally") or "").strip()
                if rid:
                    if rid not in grouped:
                        grouped[rid] = []
                        order.append(rid)
                    grouped[rid].append(row)

            for rid in order:
                r_rows = grouped[rid]
                if len(r_rows) < 2:
                    continue
                strokes: List[Dict[str, Any]] = []
                for i in range(len(r_rows) - 1):
                    r = r_rows[i]
                    nxt = r_rows[i + 1]
                    raw_type = (r.get("type") or "").strip()
                    label = SHUTTLESET_TO_SMASHLOG.get(raw_type)
                    if label is None:
                        continue
                    br_f = _safe_float(r.get("ball_round"))
                    is_serve = label == "Serve" or (br_f is not None and int(round(br_f)) == 1)
                    hh_str = (r.get("hit_height") or "").strip().replace(".0", "")
                    if hh_str in ("1", "2"):
                        is_oh = hh_str == "1"
                    elif is_serve:
                        is_oh = False
                    else:
                        continue
                    f0 = _safe_float(r.get("frame_num"))
                    f1 = _safe_float(nxt.get("frame_num"))
                    if f0 is None or f1 is None:
                        continue
                    dt_sec = (f1 - f0) / fps
                    if not (0.15 <= dt_sec <= 2.6):
                        continue

                    plr_m = _p2m(H, r.get("player_location_x"), r.get("player_location_y"))
                    opp_m = _p2m(H, r.get("opponent_location_x"), r.get("opponent_location_y"))
                    nxt_plr_m = _p2m(H, nxt.get("player_location_x"), nxt.get("player_location_y"))
                    nxt_opp_m = _p2m(H, nxt.get("opponent_location_x"), nxt.get("opponent_location_y"))
                    hit_m = _p2m(H, r.get("hit_x"), r.get("hit_y")) or (plr_m if is_serve else None)
                    land_m = _p2m(H, r.get("landing_x"), r.get("landing_y")) or _p2m(H, nxt.get("hit_x"), nxt.get("hit_y"))
                    if hit_m is None or land_m is None:
                        continue
                    if (hit_m[1] < 6.7) == (land_m[1] < 6.7):
                        continue

                    strokes.append(
                        {
                            "label": label,
                            "label_idx": class_to_idx[label],
                            "is_serve": is_serve,
                            "is_oh": is_oh,
                            "dt_sec": dt_sec,
                            "hit_m": hit_m,
                            "land_m": land_m,
                            "plr_m": plr_m if plr_m is not None else hit_m,
                            "opp_m": opp_m,
                            "nxt_plr_m": nxt_plr_m if nxt_plr_m is not None else land_m,
                            "nxt_opp_m": nxt_opp_m,
                        }
                    )
                if strokes:
                    match_ids.add(match_dir.name)
                    rallies.append({"match_id": match_dir.name, "strokes": strokes})

    return rallies, sorted(match_ids)


def _measure_arc_px(pts_2d: np.ndarray, fps: float = 30.0) -> Tuple[float, float, float, float, float]:
    """Compute (launch_speed_px_30, end_speed_px_30, launch_dy_px_30, chord_rise_px, apex_t_frac)."""
    n = len(pts_2d)
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0, 0.5
    s0 = pts_2d[0]
    s1 = pts_2d[-1]
    span_idx = max(1, n - 1)
    k_launch = min(span_idx, max(2, int(round(fps * 0.10))))
    k_end = max(0, span_idx - max(2, int(round(fps * 0.12))))
    launch_dx = float(pts_2d[k_launch, 0] - s0[0])
    launch_dy = float(pts_2d[k_launch, 1] - s0[1])
    launch_spd = (math.hypot(launch_dx, launch_dy) / max(1, k_launch)) * (fps / 30.0)
    launch_dy_30 = (launch_dy / max(1, k_launch)) * (fps / 30.0)

    end_dx = float(s1[0] - pts_2d[k_end, 0])
    end_dy = float(s1[1] - pts_2d[k_end, 1])
    end_spd = (math.hypot(end_dx, end_dy) / max(1, span_idx - k_end)) * (fps / 30.0)

    ts = np.linspace(0.0, 1.0, n)
    chord_y = s0[1] + ts * (s1[1] - s0[1])
    rises = chord_y - pts_2d[:, 1]
    best_i = int(np.argmax(rises))
    chord_rise_px = max(0.0, float(rises[best_i]))
    apex_t_frac = float(ts[best_i])
    return launch_spd, end_spd, launch_dy_30, chord_rise_px, apex_t_frac


def _project_bbox_height(foot_m: Tuple[float, float], K: np.ndarray, R: np.ndarray, cam_pos: np.ndarray, h_m: float = 1.76) -> float:
    pts = np.array([[foot_m[0], foot_m[1], 0.0], [foot_m[0], foot_m[1], h_m]], dtype=np.float64)
    uv = project_world_points(pts, K, R, cam_pos)
    return max(42.0, float(abs(uv[0, 1] - uv[1, 1])))


def _play_axis_from_world_camera(K: np.ndarray, R: np.ndarray, cam_pos: np.ndarray) -> PlayAxisGeometry:
    pts = np.array([[3.05, 10.2, 0.0], [3.05, 3.2, 0.0], [3.05, 6.7, 0.0]], dtype=np.float64)
    uv = project_world_points(pts, K, R, cam_pos)
    cA, cB, cM = uv[0], uv[1], uv[2]
    dx = float(cA[0] - cB[0])
    dy = float(cA[1] - cB[1])
    span = max(1e-6, math.hypot(dx, dy))
    if abs(dy) >= 0.42 * span:
        if cA[1] < cB[1]:
            cA, cB = cB, cA
    else:
        if cA[0] < cB[0]:
            cA, cB = cB, cA
    vx, vy = float(cA[0] - cB[0]), float(cA[1] - cB[1])
    vn = max(1e-6, math.hypot(vx, vy))
    u_x, u_y = vx / vn, vy / vn
    bhA = _project_bbox_height((3.05, 10.2), K, R, cam_pos)
    bhB = _project_bbox_height((3.05, 3.2), K, R, cam_pos)
    if abs(u_y) >= 0.75:
        vt = "rear"
    elif abs(u_x) >= 0.88 and abs(u_y) <= 0.46:
        vt = "side"
    else:
        vt = "oblique"
    return PlayAxisGeometry(u_x, u_y, float(cM[0]), float(cM[1]), vt, max(40.0, 0.5 * vn), min(bhA, bhB) / max(1.0, max(bhA, bhB)))


def _project_rallies_for_family(
    rallies: List[Dict[str, Any]],
    family: str,
    seed: int,
    add_jitter: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Project real ShuttleSet rallies through sampled cameras of one family -> (seq_rallies, baseline_rows)."""
    rng = np.random.default_rng(seed)
    seq_rallies: List[Dict[str, Any]] = []
    baseline_rows: List[Dict[str, Any]] = []
    vw, vh = 1024, 576

    for r_idx, r in enumerate(rallies):
        K, R, cam_pos = build_pinhole_camera(family, rng, vw=vw, vh=vh, deterministic_idx=r_idx)
        play_axis = _play_axis_from_world_camera(K, R, cam_pos)
        player_h_m = float(rng.uniform(1.66, 1.88)) if add_jitter else 1.76

        feats: List[np.ndarray] = []
        labels: List[int] = []
        allow_srv: List[bool] = []
        prev_oh: Optional[bool] = None
        prev_fs: Optional[float] = None
        prev_rise_bh: Optional[float] = None

        for s_i, st in enumerate(r["strokes"]):
            nxt_oh = r["strokes"][s_i + 1]["is_oh"] if s_i + 1 < len(r["strokes"]) else None
            pts_xyz, _z0, _z1 = synthesize_3d_shuttle_points(
                st["hit_m"], st["land_m"], st["dt_sec"], st["is_oh"], st["is_serve"],
                next_is_overhead=nxt_oh, fps=30.0, rng=rng,
            )
            pts_2d = project_world_points(pts_xyz, K, R, cam_pos)
            if add_jitter:
                pts_2d = pts_2d + rng.normal(0.0, 2.2, size=pts_2d.shape)

            launch_spd, end_spd, launch_dy, chord_rise, apex_t = _measure_arc_px(pts_2d, fps=30.0)

            h_uv = project_world_points(np.array([[st["plr_m"][0], st["plr_m"][1], 0.0]]), K, R, cam_pos)[0]
            h_bh = _project_bbox_height(st["plr_m"], K, R, cam_pos, h_m=player_h_m)
            nh_uv = project_world_points(np.array([[st["nxt_plr_m"][0], st["nxt_plr_m"][1], 0.0]]), K, R, cam_pos)[0]
            o_bh = _project_bbox_height(st["nxt_plr_m"], K, R, cam_pos, h_m=player_h_m)

            drop_opp = add_jitter and (rng.random() < 0.14)
            if st["opp_m"] is not None and not drop_opp:
                o_uv = project_world_points(np.array([[st["opp_m"][0], st["opp_m"][1], 0.0]]), K, R, cam_pos)[0]
                o_foot_tup: Optional[Tuple[float, float]] = (float(o_uv[0]), float(o_uv[1]))
            else:
                o_foot_tup = None

            if add_jitter:
                h_uv = h_uv + rng.normal(0.0, 3.5, size=2)
                nh_uv = nh_uv + rng.normal(0.0, 3.5, size=2)
                h_bh = max(42.0, h_bh * float(rng.uniform(0.92, 1.08)))
                o_bh = max(42.0, o_bh * float(rng.uniform(0.92, 1.08)))

            feat = extract_multiview_shot_features(
                start_px=(float(pts_2d[0, 0]), float(pts_2d[0, 1])),
                end_px=(float(pts_2d[-1, 0]), float(pts_2d[-1, 1])),
                flight_sec=st["dt_sec"],
                is_overhead=st["is_oh"],
                hitter_foot_px=(float(h_uv[0]), float(h_uv[1])),
                hitter_bh=h_bh,
                opp_foot_px=o_foot_tup,
                opp_bh=o_bh,
                next_hitter_foot_px=(float(nh_uv[0]), float(nh_uv[1])),
                play_axis=play_axis,
                launch_speed_px_30=launch_spd,
                end_speed_px_30=end_spd,
                launch_dy_px_30=launch_dy,
                chord_rise_px=chord_rise,
                apex_t_frac=apex_t,
                fps=30.0,
                is_first_in_rally=st["is_serve"],
                shot_index_in_rally=s_i,
                prev_is_overhead=prev_oh,
                prev_flight_sec=prev_fs,
                prev_peak_rise_bh=prev_rise_bh,
            )
            feats.append(feat)
            labels.append(st["label_idx"])
            allow_srv.append(st["is_serve"])
            baseline_rows.append(
                {
                    "family": family,
                    "is_first": st["is_serve"],
                    "is_oh": st["is_oh"],
                    "v_after_30": launch_spd,
                    "hitter_bh": h_bh,
                    "peak_rise_px": chord_rise,
                    "early_dy_norm": launch_dy,
                    "flight_sec": st["dt_sec"],
                    "hitter_y_frac": float(h_uv[1]) / vh,
                    "receiver_y_frac": float(nh_uv[1]) / vh,
                    "vh": float(vh),
                }
            )
            prev_oh = st["is_oh"]
            prev_fs = st["dt_sec"]
            prev_rise_bh = chord_rise / max(45.0, 0.5 * (h_bh + o_bh))

        seq_rallies.append(
            {
                "family": family,
                "match_id": r["match_id"],
                "X": np.vstack(feats),
                "y": np.array(labels, dtype=np.int64),
                "allow_serve": allow_srv,
            }
        )
    return seq_rallies, baseline_rows


def _build_mv_motion_dataset(
    raw_rallies: List[Dict[str, Any]],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project real BWF player recovery & intercept transitions across all 4 camera angles."""
    rng = np.random.default_rng(seed)
    X_l: List[np.ndarray] = []
    y_l: List[Tuple[float, float]] = []
    prev_l: List[Tuple[float, float]] = []
    next_l: List[Tuple[float, float]] = []
    vel_l: List[Tuple[float, float]] = []
    hvel_l: List[bool] = []
    dt_l: List[float] = []
    scale_l: List[Tuple[float, float]] = []
    bh_l: List[float] = []
    fam_l: List[int] = []

    for fi, fam in enumerate(CAMERA_FAMILIES):
        for r_idx, r in enumerate(raw_rallies):
            K, R, cam_pos = build_pinhole_camera(fam, rng, deterministic_idx=r_idx)
            pa = _play_axis_from_world_camera(K, R, cam_pos)
            ux, uy = pa.u_x, pa.u_y
            strokes = r["strokes"]
            for i in range(len(strokes) - 1):
                st = strokes[i]
                nxt = strokes[i + 1]
                dt_sec = st["dt_sec"]
                if not (0.15 <= dt_sec <= 2.4):
                    continue

                def _proj_f(m: Tuple[float, float]) -> Tuple[float, float]:
                    p = project_world_points(np.array([[m[0], m[1], 0.0]]), K, R, cam_pos)[0]
                    return float(p[0]), float(p[1])

                def _add(m_prev: Tuple[float, float], m_next: Tuple[float, float], m_earlier: Optional[Tuple[float, float]], dt_e: float, m_tgt: Optional[Tuple[float, float]]) -> None:
                    if math.hypot(m_next[0] - m_prev[0], m_next[1] - m_prev[1]) / max(0.05, dt_sec) > 8.5:
                        return
                    if (m_prev[1] < 6.7) != (m_next[1] < 6.7):
                        return
                    p_px = _proj_f(m_prev)
                    n_px = _proj_f(m_next)
                    bh = _project_bbox_height(m_prev, K, R, cam_pos)
                    v_px: Optional[Tuple[float, float]] = None
                    if m_earlier is not None and 0.15 <= dt_e <= 2.4:
                        e_px = _proj_f(m_earlier)
                        v_px = ((p_px[0] - e_px[0]) / dt_e, (p_px[1] - e_px[1]) / dt_e)
                    t_px = _proj_f(m_tgt) if m_tgt is not None else None
                    feats, side_sign, span_u, span_v = canonicalize_multiview_motion_px(
                        p_px, v_px, dt_sec, bh, pa, target_px=t_px
                    )
                    ndx, ndy = n_px[0] - pa.net_x, n_px[1] - pa.net_y
                    n_cu = (side_sign * (ndx * ux + ndy * uy)) / span_u
                    n_cv = (side_sign * (-ndx * uy + ndy * ux)) / span_v
                    d_cv = n_cv - float(feats[0])
                    d_cu = n_cu - float(feats[1])

                    X_l.append(feats)
                    y_l.append((d_cv, d_cu))
                    prev_l.append(p_px)
                    next_l.append(n_px)
                    vel_l.append(v_px if v_px is not None else (0.0, 0.0))
                    hvel_l.append(v_px is not None)
                    dt_l.append(dt_sec)
                    scale_l.append((span_v, span_u))
                    bh_l.append(bh)
                    fam_l.append(fi)

                dt_prev = strokes[i - 1]["dt_sec"] if i > 0 else 0.0
                # Hitter tactical recovery (unconditional)
                if nxt["nxt_opp_m"] is not None:
                    _add(st["plr_m"], nxt["nxt_opp_m"], strokes[i - 1]["opp_m"] if i > 0 else None, dt_prev, None)
                # Receiver movement (unconditional tracker prior)
                if st["opp_m"] is not None:
                    _add(st["opp_m"], nxt["plr_m"], strokes[i - 1]["plr_m"] if i > 0 else None, dt_prev, None)

    return (
        np.vstack(X_l),
        np.array(y_l, dtype=np.float32),
        np.array(prev_l, dtype=np.float32),
        np.array(next_l, dtype=np.float32),
        np.array(vel_l, dtype=np.float32),
        np.array(hvel_l, dtype=bool),
        np.array(dt_l, dtype=np.float32),
        np.array(scale_l, dtype=np.float32),
        np.array(bh_l, dtype=np.float32),
        np.array(fam_l, dtype=np.int32),
    )


def _train_mv_shot_seq_net(
    train_rallies: List[Dict[str, Any]],
    val_rallies: List[Dict[str, Any]],
    seed: int = 42,
    epochs: int = 28,
    batch_size: int = 128,
    lr: float = 3e-3,
    hidden_dim: int = 80,
) -> Tuple[Any, Dict[str, Any]]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    X_tr_flat = np.vstack([r["X"] for r in train_rallies])
    y_tr_flat = np.concatenate([r["y"] for r in train_rallies])
    feat_mean = X_tr_flat.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(1e-3, X_tr_flat.std(axis=0)).astype(np.float32)

    counts = np.bincount(y_tr_flat, minlength=len(SHOT_CLASSES)).astype(np.float64)
    inv_w = np.sqrt(counts.sum() / np.maximum(1.0, counts * len(SHOT_CLASSES)))
    inv_w = (inv_w / np.mean(inv_w)).astype(np.float32)

    model = build_shot_seq_net(
        in_dim=len(MULTIVIEW_FEATURE_NAMES), hidden_dim=hidden_dim, num_classes=len(SHOT_CLASSES), dropout=0.15
    )
    with torch.no_grad():
        model.feat_mean.copy_(torch.from_numpy(feat_mean))
        model.feat_std.copy_(torch.from_numpy(feat_std))

    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(inv_w), ignore_index=-100, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1.5e-4)

    def _predict_probs(r_list: List[Dict[str, Any]]) -> np.ndarray:
        model.eval()
        out_p: List[np.ndarray] = []
        with torch.inference_mode():
            for st in range(0, len(r_list), 256):
                batch = r_list[st : st + 256]
                lens = [len(r["y"]) for r in batch]
                max_t = max(lens)
                xb = torch.zeros((len(batch), max_t, len(MULTIVIEW_FEATURE_NAMES)), dtype=torch.float32)
                for bi, r in enumerate(batch):
                    xb[bi, : lens[bi]] = torch.from_numpy(r["X"])
                probs = torch.softmax(model(xb, torch.tensor(lens, dtype=torch.long)), dim=-1).numpy()
                for bi, tl in enumerate(lens):
                    out_p.append(probs[bi, :tl])
        return np.vstack(out_p)

    y_val = np.concatenate([r["y"] for r in val_rallies])
    val_mask = [m for r in val_rallies for m in r["allow_serve"]]
    best_f1 = -1.0
    best_ep = 0
    best_sd: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_rallies))
        ep_loss = 0.0
        n_b = 0
        for st in range(0, len(order), batch_size):
            batch = [train_rallies[int(i)] for i in order[st : st + batch_size]]
            lens = [len(r["y"]) for r in batch]
            max_t = max(lens)
            xb = np.zeros((len(batch), max_t, len(MULTIVIEW_FEATURE_NAMES)), dtype=np.float32)
            yb = np.full((len(batch), max_t), -100, dtype=np.int64)
            for bi, r in enumerate(batch):
                tl = lens[bi]
                xb[bi, :tl] = r["X"]
                yb[bi, :tl] = r["y"]
            optimizer.zero_grad()
            logits = model(torch.from_numpy(xb), torch.tensor(lens, dtype=torch.long))
            loss = criterion(logits.reshape(-1, len(SHOT_CLASSES)), torch.from_numpy(yb).reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        vp = _mask_probs_serve(_predict_probs(val_rallies), val_mask)
        v_pred = np.argmax(vp, axis=1)
        va_acc = float(accuracy_score(y_val, v_pred))
        va_f1 = float(f1_score(y_val, v_pred, average="macro", zero_division=0))
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 7, 14, 21, epochs):
            print(f"  [MV-ShotSeqNet ep {ep:02d}/{epochs}] loss={ep_loss/max(1,n_b):.4f} val_acc={va_acc:.4f} val_macro_f1={va_f1:.4f}", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {
        "best_epoch": best_ep,
        "best_val_macro_f1": round(best_f1, 4),
        "train_sec": round(time.perf_counter() - t0, 2),
        "predict_fn": _predict_probs,
    }


def _train_mv_motion_net(
    raw_train: List[Dict[str, Any]],
    raw_val: List[Dict[str, Any]],
    raw_test: List[Dict[str, Any]],
    out_motion: pathlib.Path,
    seed: int = 42,
    epochs: int = 28,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    print("\nBuilding multi-angle PlayerMotionNet v2 dataset...", flush=True)
    X_tr, y_tr, _, _, _, _, _, sc_tr, bh_tr, _ = _build_mv_motion_dataset(raw_train, seed=seed + 10)
    X_va, y_va, p_va, n_va, _, _, _, sc_va, bh_va, _ = _build_mv_motion_dataset(raw_val, seed=seed + 20)
    X_te, y_te, p_te, n_te, v_te, hv_te, dt_te, sc_te, bh_te, fam_te = _build_mv_motion_dataset(raw_test, seed=seed + 30)
    print(f"  Motion transitions: train={len(X_tr)} val={len(X_va)} test={len(X_te)}", flush=True)

    torch.manual_seed(seed)
    model = build_player_motion_net(in_dim=MOTION_IN_DIM, hidden_dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    # Normalize loss in player-height units (1.0 bh ~ 1.76m)
    bh_scale_tr = torch.from_numpy(sc_tr / np.maximum(42.0, bh_tr[:, None]))
    X_va_t = torch.from_numpy(X_va)
    y_va_t = torch.from_numpy(y_va)
    bh_scale_va = torch.from_numpy(sc_va / np.maximum(42.0, bh_va[:, None]))

    best_err = 1e9
    best_ep = 0
    best_sd: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()
    n_tr = X_tr_t.size(0)
    bs = 1024

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            out = model(X_tr_t[idx])
            err_bh = (out[:, :2] - y_tr_t[idx]) * bh_scale_tr[idx]
            log_sig = out[:, 2:3]
            var = torch.exp(2.0 * log_sig)
            nll = 0.5 * ((err_bh ** 2).sum(dim=-1, keepdim=True) / var + 2.0 * log_sig).mean()
            huber = F.smooth_l1_loss(err_bh, torch.zeros_like(err_bh), beta=0.30)
            loss = 0.30 * nll + huber
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.inference_mode():
            vo = model(X_va_t)
            va_err_bh = float(torch.linalg.norm((vo[:, :2] - y_va_t) * bh_scale_va, dim=-1).mean().item())
        if va_err_bh < best_err:
            best_err = va_err_bh
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, epochs):
            print(f"  [MV-MotionNet ep {ep:02d}/{epochs}] loss={ep_loss/max(1,n_b):.4f} val_err_bh={va_err_bh:.4f}", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    with torch.inference_mode():
        to = model(torch.from_numpy(X_te)).numpy()
    err_nn_bh = np.linalg.norm((to[:, :2] - y_te) * (sc_te / np.maximum(42.0, bh_te[:, None])), axis=1)
    err_hold_bh = np.linalg.norm(n_te - p_te, axis=1) / np.maximum(42.0, bh_te)
    # Damped constant-velocity pixel baseline
    cv_pred = p_te.copy()
    for i in range(len(p_te)):
        if hv_te[i]:
            damp = 0.85 ** min(8.0, max(1.0, float(dt_te[i]) * 30.0))
            cv_pred[i] += v_te[i] * float(dt_te[i]) * damp
    err_cv_bh = np.linalg.norm(n_te - cv_pred, axis=1) / np.maximum(42.0, bh_te)

    per_family: Dict[str, Any] = {}
    for fi, fam in enumerate(CAMERA_FAMILIES):
        m = fam_te == fi
        per_family[fam] = {
            "static_hold_mean_bh": round(float(np.mean(err_hold_bh[m])), 4),
            "const_vel_mean_bh": round(float(np.mean(err_cv_bh[m])), 4),
            "mv_motion_net_mean_bh": round(float(np.mean(err_nn_bh[m])), 4),
            "mv_motion_net_within_0_5bh": round(float(np.mean(err_nn_bh[m] <= 0.5)), 4),
            "samples": int(np.sum(m)),
        }

    out_motion.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": "MultiViewPlayerMotionNet_v2",
            "dataset": "ShuttleSet projected across 4 camera families",
            "trained_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "metrics": {
                "overall_mean_bh": round(float(np.mean(err_nn_bh)), 4),
                "overall_hold_mean_bh": round(float(np.mean(err_hold_bh)), 4),
            },
        },
        str(out_motion),
    )

    print(f"Saved MultiViewPlayerMotionNet v2: {out_motion} ({out_motion.stat().st_size / 1024:.1f} KB)")
    print(f"  Overall mean error (bh): hold={np.mean(err_hold_bh):.3f} cv={np.mean(err_cv_bh):.3f} mv_nn={np.mean(err_nn_bh):.3f}")
    for fam, d in per_family.items():
        print(f"    {fam:15s}: hold={d['static_hold_mean_bh']:.3f}bh cv={d['const_vel_mean_bh']:.3f}bh nn={d['mv_motion_net_mean_bh']:.3f}bh (<=0.5bh: {d['mv_motion_net_within_0_5bh']*100:.1f}%)")
    return {
        "best_epoch": best_ep,
        "train_sec": round(time.perf_counter() - t0, 2),
        "model_size_bytes": out_motion.stat().st_size,
        "overall": {
            "static_hold_mean_bh": round(float(np.mean(err_hold_bh)), 4),
            "const_vel_mean_bh": round(float(np.mean(err_cv_bh)), 4),
            "mv_motion_net_mean_bh": round(float(np.mean(err_nn_bh)), 4),
            "mv_motion_net_within_0_5bh": round(float(np.mean(err_nn_bh <= 0.5)), 4),
            "samples": int(len(err_nn_bh)),
        },
        "per_camera_family": per_family,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Version 2 Multi-Angle Badminton AI Models.")
    parser.add_argument("--dataset-dir", default="data/shuttleset")
    parser.add_argument("--out-hgb", default="weights/shot_multiview_hgb_v2.joblib")
    parser.add_argument("--out-seq", default="weights/shot_multiview_seq_v2.pt")
    parser.add_argument("--out-motion", default="weights/player_motion_multiview_v2.pt")
    parser.add_argument("--out-metrics", default="eval/multiview_v2_metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-epochs", type=int, default=28)
    parser.add_argument("--motion-epochs", type=int, default=28)
    args = parser.parse_args()

    import joblib
    import torch

    raw_rallies, match_ids = _load_raw_shuttleset_rallies(pathlib.Path(args.dataset_dir))
    rng = np.random.default_rng(args.seed)
    shuffled = list(match_ids)
    rng.shuffle(shuffled)
    n_m = len(shuffled)
    n_test = max(1, round(n_m * 0.16))
    n_val = max(1, round(n_m * 0.16))
    test_matches = set(shuffled[:n_test])
    val_matches = set(shuffled[n_test : n_test + n_val])
    train_matches = set(shuffled[n_test + n_val :])

    raw_train = [r for r in raw_rallies if r["match_id"] in train_matches]
    raw_val = [r for r in raw_rallies if r["match_id"] in val_matches]
    raw_test = [r for r in raw_rallies if r["match_id"] in test_matches]

    print(f"Loaded {len(raw_rallies)} real BWF rallies across {n_m} matches ({len(train_matches)}/{len(val_matches)}/{len(test_matches)}).", flush=True)
    print("Projecting rallies across 4 camera families (rear_broadcast, rear_low_club, oblique_corner, side_net)...", flush=True)

    tr_rallies: List[Dict[str, Any]] = []
    va_rallies: List[Dict[str, Any]] = []
    te_by_fam: Dict[str, List[Dict[str, Any]]] = {}
    te_base_by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for fi, fam in enumerate(CAMERA_FAMILIES):
        r_tr, _ = _project_rallies_for_family(raw_train, fam, seed=args.seed + fi * 100 + 1, add_jitter=True)
        r_va, _ = _project_rallies_for_family(raw_val, fam, seed=args.seed + fi * 100 + 2, add_jitter=False)
        r_te, b_te = _project_rallies_for_family(raw_test, fam, seed=args.seed + fi * 100 + 3, add_jitter=False)
        tr_rallies.extend(r_tr)
        va_rallies.extend(r_va)
        te_by_fam[fam] = r_te
        te_base_by_fam[fam] = b_te

    X_tr = np.vstack([r["X"] for r in tr_rallies])
    y_tr = np.concatenate([r["y"] for r in tr_rallies])
    X_va = np.vstack([r["X"] for r in va_rallies])
    y_va = np.concatenate([r["y"] for r in va_rallies])
    va_mask = [m for r in va_rallies for m in r["allow_serve"]]
    print(f"Projected strokes: train={len(y_tr)} val={len(y_va)} test={sum(len(r['y']) for f in CAMERA_FAMILIES for r in te_by_fam[f])}", flush=True)

    sw_tr = np.sqrt(compute_sample_weight("balanced", y_tr))
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=420,
        max_leaf_nodes=55,
        min_samples_leaf=25,
        l2_regularization=1.2,
        random_state=args.seed,
    )
    hgb.fit(X_tr, y_tr, sample_weight=sw_tr)
    hgb_va_p = _mask_probs_serve(hgb.predict_proba(X_va), va_mask)
    hgb_va_f1 = float(f1_score(y_va, np.argmax(hgb_va_p, axis=1), average="macro", zero_division=0))
    print(f"[VAL] MultiViewHGB v2: macro_f1={hgb_va_f1:.4f}", flush=True)

    print(f"\nTraining MultiViewShotSeqNet v2 BiGRU ({args.seq_epochs} epochs, 28D, 7 classes)...", flush=True)
    seq_model, seq_info = _train_mv_shot_seq_net(tr_rallies, va_rallies, seed=args.seed, epochs=args.seq_epochs)
    seq_predict = seq_info.pop("predict_fn")
    seq_va_p = _mask_probs_serve(seq_predict(va_rallies), va_mask)

    best_alpha = 0.65
    best_ens_f1 = -1.0
    for a in (0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        ep_p = _mask_probs_serve(a * seq_va_p + (1.0 - a) * hgb_va_p, va_mask)
        f1 = float(f1_score(y_va, np.argmax(ep_p, axis=1), average="macro", zero_division=0))
        if f1 > best_ens_f1:
            best_ens_f1 = f1
            best_alpha = a
    print(f"[VAL] Best multi-view ensemble alpha={best_alpha:.2f} (val_macro_f1={best_ens_f1:.4f})", flush=True)

    # Evaluate overall and per camera angle on held-out BWF test matches
    class_to_idx = {c: i for i, c in enumerate(SHOT_CLASSES)}
    per_cam: Dict[str, Any] = {}
    all_yt: List[np.ndarray] = []
    all_yp: List[np.ndarray] = []
    all_heur: List[np.ndarray] = []

    for fam in CAMERA_FAMILIES:
        r_te = te_by_fam[fam]
        X_f = np.vstack([r["X"] for r in r_te])
        y_f = np.concatenate([r["y"] for r in r_te])
        m_f = [m for r in r_te for m in r["allow_serve"]]
        ph = _mask_probs_serve(hgb.predict_proba(X_f), m_f)
        ps = _mask_probs_serve(seq_predict(r_te), m_f)
        pe = _mask_probs_serve(best_alpha * ps + (1.0 - best_alpha) * ph, m_f)
        yp = np.argmax(pe, axis=1)

        heur_preds = np.array(
            [
                class_to_idx.get(
                    _classify_shot_type_uncalibrated(
                        b["is_first"], b["is_oh"], b["v_after_30"], b["hitter_bh"],
                        b["peak_rise_px"], b["early_dy_norm"], b["flight_sec"],
                        b["hitter_y_frac"], b["receiver_y_frac"], b["vh"],
                    ) or "Drive",
                    class_to_idx["Drive"],
                )
                for b in te_base_by_fam[fam]
            ],
            dtype=np.int64,
        )
        all_yt.append(y_f)
        all_yp.append(yp)
        all_heur.append(heur_preds)

        per_cam[fam] = {
            "heur_v1_accuracy": round(float(accuracy_score(y_f, heur_preds)), 4),
            "heur_v1_macro_f1": round(float(f1_score(y_f, heur_preds, average="macro", zero_division=0)), 4),
            "hgb_v2_accuracy": round(float(accuracy_score(y_f, np.argmax(ph, axis=1))), 4),
            "hgb_v2_macro_f1": round(float(f1_score(y_f, np.argmax(ph, axis=1), average="macro", zero_division=0)), 4),
            "seq_v2_accuracy": round(float(accuracy_score(y_f, np.argmax(ps, axis=1))), 4),
            "seq_v2_macro_f1": round(float(f1_score(y_f, np.argmax(ps, axis=1), average="macro", zero_division=0)), 4),
            "ensemble_accuracy": round(float(accuracy_score(y_f, yp)), 4),
            "ensemble_macro_f1": round(float(f1_score(y_f, yp, average="macro", zero_division=0)), 4),
            "non_serve_6class": _non_serve_metrics(y_f, yp),
        }

    yt_all = np.concatenate(all_yt)
    yp_all = np.concatenate(all_yp)
    yh_all = np.concatenate(all_heur)
    report = classification_report(yt_all, yp_all, target_names=list(SHOT_CLASSES), output_dict=True, zero_division=0)

    out_hgb = pathlib.Path(args.out_hgb)
    out_seq = pathlib.Path(args.out_seq)
    out_hgb.parent.mkdir(parents=True, exist_ok=True)
    trained_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    joblib.dump(
        {
            "model": hgb,
            "model_name": "MultiViewHGB_v2",
            "classes": list(SHOT_CLASSES),
            "feature_names": list(MULTIVIEW_FEATURE_NAMES),
            "dataset": "ShuttleSet projected across 4 camera families (MIT)",
            "trained_at": trained_at,
        },
        str(out_hgb),
        compress=3,
    )
    torch.save(
        {
            "state_dict": seq_model.state_dict(),
            "model_name": "MultiViewShotSeqNet_v2",
            "classes": list(SHOT_CLASSES),
            "feature_names": list(MULTIVIEW_FEATURE_NAMES),
            "in_dim": len(MULTIVIEW_FEATURE_NAMES),
            "hidden_dim": 80,
            "ensemble_seq_weight": best_alpha,
            "dataset": "ShuttleSet projected across 4 camera families (MIT)",
            "trained_at": trained_at,
        },
        str(out_seq),
    )

    print(f"\nSaved MultiViewHGB v2: {out_hgb} ({out_hgb.stat().st_size / 1024:.1f} KB)")
    print(f"Saved MultiViewShotSeqNet v2: {out_seq} ({out_seq.stat().st_size / 1024:.1f} KB)")
    print(f"\nHeld-out BWF multi-angle test ({len(yt_all)} strokes = 7 matches x 4 camera families):")
    print(f"  Heur v1 overall:  acc={accuracy_score(yt_all, yh_all):.4f} macro_f1={f1_score(yt_all, yh_all, average='macro', zero_division=0):.4f}")
    print(f"  Ens v2 overall:   acc={accuracy_score(yt_all, yp_all):.4f} macro_f1={f1_score(yt_all, yp_all, average='macro', zero_division=0):.4f}")
    for fam, d in per_cam.items():
        print(f"    {fam:15s}: heur_v1={d['heur_v1_accuracy']*100:.1f}% (F1={d['heur_v1_macro_f1']:.3f}) -> ens_v2={d['ensemble_accuracy']*100:.1f}% (F1={d['ensemble_macro_f1']:.3f})")
    for cls in SHOT_CLASSES:
        p = report[cls]
        print(f"    {cls:6s}: P={p['precision']:.3f} R={p['recall']:.3f} F1={p['f1-score']:.3f} (n={int(p['support'])})")

    motion_metrics = _train_mv_motion_net(
        raw_train, raw_val, raw_test, pathlib.Path(args.out_motion), seed=args.seed, epochs=args.motion_epochs
    )

    out_metrics = pathlib.Path(args.out_metrics)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics_doc = {
        "run_id": "training_run_2_multiview_v2",
        "dataset": "ShuttleSet (real human-annotated BWF singles matches) projected via 3D pinhole cameras across 4 camera families",
        "evaluation_scope": "Multi-angle 2D projected shuttle & player kinematics on 7 held-out BWF matches (NOT end-to-end raw video TrackNetV3 labels)",
        "seed": args.seed,
        "camera_families": list(CAMERA_FAMILIES),
        "split": {
            "total_matches": n_m,
            "train_matches": len(train_matches),
            "val_matches": len(val_matches),
            "test_matches": len(test_matches),
            "train_shot_samples": int(len(y_tr)),
            "val_shot_samples": int(len(y_va)),
            "test_shot_samples_all_4_angles": int(len(yt_all)),
        },
        "shot_classifier_v2": {
            "feature_count": len(MULTIVIEW_FEATURE_NAMES),
            "feature_names": list(MULTIVIEW_FEATURE_NAMES),
            "selected_ensemble_seq_weight": best_alpha,
            "val_hgb_macro_f1": round(hgb_va_f1, 4),
            "val_ensemble_macro_f1": round(best_ens_f1, 4),
            "seq_training": seq_info,
            "model_sizes_bytes": {
                "shot_multiview_hgb_v2_joblib": out_hgb.stat().st_size,
                "shot_multiview_seq_v2_pt": out_seq.stat().st_size,
            },
            "overall_heur_v1": {
                "accuracy": round(float(accuracy_score(yt_all, yh_all)), 4),
                "macro_f1": round(float(f1_score(yt_all, yh_all, average="macro", zero_division=0)), 4),
            },
            "overall_ensemble_v2": {
                "accuracy": round(float(accuracy_score(yt_all, yp_all)), 4),
                "macro_f1": round(float(f1_score(yt_all, yp_all, average="macro", zero_division=0)), 4),
                "weighted_f1": round(float(f1_score(yt_all, yp_all, average="weighted", zero_division=0)), 4),
                "non_serve_6class": _non_serve_metrics(yt_all, yp_all),
            },
            "per_camera_family": per_cam,
            "per_class": {
                cls: {
                    "precision": round(float(report[cls]["precision"]), 4),
                    "recall": round(float(report[cls]["recall"]), 4),
                    "f1": round(float(report[cls]["f1-score"]), 4),
                    "support": int(report[cls]["support"]),
                }
                for cls in SHOT_CLASSES
            },
        },
        "player_motion_v2": motion_metrics,
        "test_match_ids": sorted(test_matches),
    }
    out_metrics.write_text(json.dumps(metrics_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
