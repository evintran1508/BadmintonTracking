"""Train Version 3 unified fused shot classifier (50D) and V3 player motion model (hidden=96).

Uses all 44 real ShuttleSet matches with strict match-level 30/7/7 train/val/test split,
zero target leakage (universal aerodynamic drag/gravity model), realistic TrackNetV3 noise,
15% shuttle frame dropout, homography jitter, and 35% court-meter modality dropout.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ai_core.multi_view import (
    CAMERA_FAMILIES,
    build_pinhole_camera,
    project_world_points,
    synthesize_3d_shuttle_points,
)
from ai_core.player_motion import (
    MOTION_IN_DIM,
    build_player_motion_net,
    canonicalize_motion_inputs,
    default_v3_motion_model_path,
)
from ai_core.shot_classifier import (
    SHOT_CLASSES,
    V3_SHOT_FEATURE_NAMES,
    build_v3_shot_seq_net,
    default_v3_shot_model_path,
    default_v3_shot_seq_model_path,
    extract_v3_shot_features,
)
from scripts.train_multiview_v2 import (
    _load_raw_shuttleset_rallies,
    _measure_arc_px,
    _play_axis_from_world_camera,
    _project_bbox_height,
)


def _apply_mask_probs_serve(probs: np.ndarray, allow_serve: np.ndarray) -> np.ndarray:
    out = probs.copy()
    srv_idx = SHOT_CLASSES.index("Serve")
    mask = ~allow_serve
    out[mask, srv_idx] = 0.0
    return out


def _project_rallies_v3(
    rallies: List[Dict[str, Any]],
    family: str,
    seed: int,
    *,
    add_noise: bool = False,
    p_drop_court: float = 0.0,
    force_court: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Build 50D fused sequences across one camera family with optional realistic noise & dropout."""
    rng = np.random.default_rng(seed)
    seq_rallies: List[Dict[str, Any]] = []
    vw, vh = 1024, 576

    for r_idx, r in enumerate(rallies):
        K, R, cam_pos = build_pinhole_camera(family, rng, vw=vw, vh=vh, deterministic_idx=r_idx)
        play_axis = _play_axis_from_world_camera(K, R, cam_pos)
        player_h_m = float(rng.uniform(1.66, 1.88)) if add_noise else 1.76
        if force_court is not None:
            use_court = force_court
        else:
            use_court = bool(rng.random() >= p_drop_court)

        feats: List[np.ndarray] = []
        labels: List[int] = []
        allow_srv: List[bool] = []
        prev_oh: Optional[bool] = None
        prev_fs: Optional[float] = None
        prev_rise_bh: Optional[float] = None
        prev_from_m: Optional[Tuple[float, float]] = None
        prev_to_m: Optional[Tuple[float, float]] = None

        for s_i, st in enumerate(r["strokes"]):
            nxt_oh = r["strokes"][s_i + 1]["is_oh"] if s_i + 1 < len(r["strokes"]) else None
            pts_xyz, _z0, _z1 = synthesize_3d_shuttle_points(
                st["hit_m"], st["land_m"], st["dt_sec"], st["is_oh"], st["is_serve"],
                next_is_overhead=nxt_oh, fps=30.0, rng=rng,
            )
            pts_2d = project_world_points(pts_xyz, K, R, cam_pos)
            if add_noise:
                pts_2d = pts_2d + rng.normal(0.0, 2.5, size=pts_2d.shape)
                # Random shuttle frame dropout (15%) with linear recovery mimicking TrackNetV3 gaps
                if len(pts_2d) >= 5:
                    keep = rng.random(len(pts_2d)) >= 0.15
                    keep[0] = True
                    keep[-1] = True
                    if not np.all(keep):
                        idx_all = np.arange(len(pts_2d))
                        idx_k = idx_all[keep]
                        pts_2d[:, 0] = np.interp(idx_all, idx_k, pts_2d[keep, 0])
                        pts_2d[:, 1] = np.interp(idx_all, idx_k, pts_2d[keep, 1])

            launch_spd, end_spd, launch_dy, chord_rise, apex_t = _measure_arc_px(pts_2d, fps=30.0)
            h_uv = project_world_points(np.array([[st["plr_m"][0], st["plr_m"][1], 0.0]]), K, R, cam_pos)[0]
            h_bh = _project_bbox_height(st["plr_m"], K, R, cam_pos, h_m=player_h_m)
            nh_uv = project_world_points(np.array([[st["nxt_plr_m"][0], st["nxt_plr_m"][1], 0.0]]), K, R, cam_pos)[0]
            o_bh = _project_bbox_height(st["nxt_plr_m"], K, R, cam_pos, h_m=player_h_m)

            drop_opp = add_noise and (rng.random() < 0.14)
            if st["opp_m"] is not None and not drop_opp:
                o_uv = project_world_points(np.array([[st["opp_m"][0], st["opp_m"][1], 0.0]]), K, R, cam_pos)[0]
                o_foot_tup: Optional[Tuple[float, float]] = (float(o_uv[0]), float(o_uv[1]))
            else:
                o_foot_tup = None

            if use_court:
                if add_noise:
                    fm = (float(st["hit_m"][0] + rng.normal(0.0, 0.15)), float(st["hit_m"][1] + rng.normal(0.0, 0.15)))
                    tm = (float(st["land_m"][0] + rng.normal(0.0, 0.15)), float(st["land_m"][1] + rng.normal(0.0, 0.15)))
                    hm = (float(st["plr_m"][0] + rng.normal(0.0, 0.12)), float(st["plr_m"][1] + rng.normal(0.0, 0.12)))
                    om = (
                        (float(st["opp_m"][0] + rng.normal(0.0, 0.12)), float(st["opp_m"][1] + rng.normal(0.0, 0.12)))
                        if (st["opp_m"] is not None and not drop_opp)
                        else None
                    )
                else:
                    fm = st["hit_m"]
                    tm = st["land_m"]
                    hm = st["plr_m"]
                    om = st["opp_m"]
                p_fm, p_tm = prev_from_m, prev_to_m
            else:
                fm = tm = hm = om = p_fm = p_tm = None

            vec = extract_v3_shot_features(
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
                from_m=fm,
                to_m=tm,
                hitter_m=hm,
                opp_m=om,
                prev_from_m=p_fm,
                prev_to_m=p_tm,
            )
            feats.append(vec)
            labels.append(st["label_idx"])
            allow_srv.append(bool(st["is_serve"]))

            mean_bh = max(45.0, 0.5 * (h_bh + o_bh))
            prev_oh = st["is_oh"]
            prev_fs = st["dt_sec"]
            prev_rise_bh = max(0.0, chord_rise) / mean_bh
            prev_from_m = fm
            prev_to_m = tm

        seq_rallies.append(
            {
                "match_id": r["match_id"],
                "family": family,
                "X": np.vstack(feats).astype(np.float32),
                "y": np.array(labels, dtype=np.int64),
                "allow_serve": np.array(allow_srv, dtype=bool),
            }
        )
    return seq_rallies


def _flatten(seqs: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.vstack([s["X"] for s in seqs]).astype(np.float32),
        np.concatenate([s["y"] for s in seqs]).astype(np.int64),
        np.concatenate([s["allow_serve"] for s in seqs]).astype(bool),
    )


def _predict_seq_logits(model: Any, seqs: List[Dict[str, Any]], device: str) -> np.ndarray:
    import torch

    outs: List[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for s in seqs:
            t_x = torch.from_numpy(s["X"]).unsqueeze(0).to(device)
            logits = model(t_x)[0].cpu().numpy().astype(np.float64)
            outs.append(logits)
    return np.vstack(outs)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best_t = 1.0
    best_nll = 1e9
    for t in np.linspace(0.6, 2.2, 17):
        probs = _softmax(logits / t)
        p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
        nll = float(-np.mean(np.log(p_true)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def _eval_probs(probs: np.ndarray, y: np.ndarray, allow_srv: np.ndarray) -> Dict[str, Any]:
    masked = _apply_mask_probs_serve(probs, allow_srv)
    preds = np.argmax(masked, axis=1)
    acc = float(accuracy_score(y, preds))
    mf1 = float(f1_score(y, preds, average="macro"))
    per_cls = f1_score(y, preds, labels=list(range(len(SHOT_CLASSES))), average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(SHOT_CLASSES, per_cls)},
    }


def _train_motion_v3(
    train_rallies: List[Dict[str, Any]],
    val_rallies: List[Dict[str, Any]],
    test_rallies: List[Dict[str, Any]],
    out_path: pathlib.Path,
) -> Dict[str, Any]:
    """Train V3 PlayerMotionNet (hidden=96, Huber loss) on real ShuttleSet transitions."""
    import torch
    import torch.nn as nn

    def build_transitions(rallies: List[Dict[str, Any]], add_noise: bool, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        dt_arr: List[float] = []
        for r in rallies:
            sts = r["strokes"]
            for i in range(len(sts)):
                st = sts[i]
                prev_m = st["plr_m"]
                nxt_m = st["nxt_opp_m"]
                if prev_m is None or nxt_m is None:
                    continue
                if i > 0 and sts[i - 1]["nxt_opp_m"] is not None:
                    dt_prev = max(0.15, sts[i - 1]["dt_sec"])
                    vel = ((prev_m[0] - sts[i - 1]["nxt_opp_m"][0]) / dt_prev, (prev_m[1] - sts[i - 1]["nxt_opp_m"][1]) / dt_prev)
                else:
                    vel = None
                p_in = prev_m
                t_in = st["land_m"]
                if add_noise:
                    p_in = (p_in[0] + float(rng.normal(0, 0.12)), p_in[1] + float(rng.normal(0, 0.12)))
                    if t_in is not None:
                        t_in = (t_in[0] + float(rng.normal(0, 0.15)), t_in[1] + float(rng.normal(0, 0.15)))
                for tgt in (t_in, None):
                    f, side = canonicalize_motion_inputs(p_in, vel, st["dt_sec"], target_m=tgt)
                    tu_x = (side * (nxt_m[0] - 3.05)) / 3.05
                    tu_y = (side * (nxt_m[1] - 6.70)) / 6.70
                    du = np.array([tu_x - float(f[0]), tu_y - float(f[1])], dtype=np.float32)
                    xs.append(f)
                    ys.append(du)
                    dt_arr.append(st["dt_sec"])
        return np.vstack(xs).astype(np.float32), np.vstack(ys).astype(np.float32), np.array(dt_arr, dtype=np.float32)

    X_tr, y_tr, _ = build_transitions(train_rallies, add_noise=True, seed=301)
    X_va, y_va, _ = build_transitions(val_rallies, add_noise=False, seed=302)
    X_te, y_te, _ = build_transitions(test_rallies, add_noise=False, seed=303)

    torch.manual_seed(42)
    model = build_player_motion_net(in_dim=MOTION_IN_DIM, hidden_dim=96)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)
    huber = nn.HuberLoss(delta=0.18, reduction="none")

    def eval_mae_m(X: np.ndarray, y: np.ndarray, cond_mask: np.ndarray) -> Tuple[float, float]:
        model.eval()
        with torch.inference_mode():
            pred = model(torch.from_numpy(X[cond_mask])).numpy()[:, :2]
        err = y[cond_mask] - pred
        err_m = np.hypot(err[:, 0] * 3.05, err[:, 1] * 6.70)
        return round(float(np.mean(err_m)), 4), round(float(np.mean(err_m <= 1.0)), 4)

    best_va = 999.0
    best_sd = None
    bs = 512
    n_tr = len(X_tr)
    for ep in range(28):
        model.train()
        perm = np.random.default_rng(100 + ep).permutation(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            bx = torch.from_numpy(X_tr[idx])
            by = torch.from_numpy(y_tr[idx])
            out = model(bx)
            pred_du = out[:, :2]
            log_sig = out[:, 2:3]
            sig = torch.exp(log_sig)
            loss_h = huber(pred_du, by).mean(dim=1, keepdim=True)
            loss_nll = 0.5 * ((pred_du - by) ** 2 / (sig ** 2 + 1e-4) + 2.0 * log_sig).mean(dim=1, keepdim=True)
            loss = (loss_h + 0.12 * loss_nll).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        va_un, _ = eval_mae_m(X_va, y_va, X_va[:, 7] < 0.5)
        va_co, _ = eval_mae_m(X_va, y_va, X_va[:, 7] > 0.5)
        va_score = 0.5 * (va_un + va_co)
        if va_score < best_va:
            best_va = va_score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    te_un_mae, te_un_1m = eval_mae_m(X_te, y_te, X_te[:, 7] < 0.5)
    te_co_mae, te_co_1m = eval_mae_m(X_te, y_te, X_te[:, 7] > 0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_sd,
            "model_name": "PlayerMotionNetV3",
            "in_dim": MOTION_IN_DIM,
            "hidden_dim": 96,
            "dataset": "ShuttleSet 44 matches (30/7/7)",
            "metrics": {
                "uncond_mae_m": te_un_mae,
                "uncond_within_1m": te_un_1m,
                "cond_mae_m": te_co_mae,
                "cond_within_1m": te_co_1m,
            },
        },
        str(out_path),
    )
    return {
        "n_train": int(n_tr),
        "n_test_transitions": int(len(X_te) // 2),
        "uncond_mae_m": te_un_mae,
        "uncond_within_1m": te_un_1m,
        "cond_mae_m": te_co_mae,
        "cond_within_1m": te_co_1m,
        "weights_kb": round(out_path.stat().st_size / 1024.0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train V3 unified shot classifier (50D) and motion model.")
    parser.add_argument("--dataset", default="data/shuttleset")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--out-json", default="eval/v3_metrics.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = pathlib.Path(args.dataset)
    if not (ds / "set").exists():
        print(f"Missing ShuttleSet dataset at {ds / 'set'}", file=sys.stderr)
        return 2

    print("Loading ShuttleSet real human-annotated BWF rallies...", flush=True)
    rallies, match_ids = _load_raw_shuttleset_rallies(ds)
    rng = np.random.default_rng(42)
    shuffled = list(match_ids)
    rng.shuffle(shuffled)
    tr_ids = set(shuffled[:30])
    va_ids = set(shuffled[30:37])
    te_ids = set(shuffled[37:])

    train_r = [r for r in rallies if r["match_id"] in tr_ids]
    val_r = [r for r in rallies if r["match_id"] in va_ids]
    test_r = [r for r in rallies if r["match_id"] in te_ids]
    print(f"Split: {len(tr_ids)}/{len(va_ids)}/{len(te_ids)} matches | rallies={len(train_r)}/{len(val_r)}/{len(test_r)}", flush=True)

    # Build multi-camera datasets with modality dropout (p_drop_court=0.35 on train)
    tr_seqs: List[Dict[str, Any]] = []
    va_seqs: List[Dict[str, Any]] = []
    te_with_court: Dict[str, List[Dict[str, Any]]] = {}
    te_no_court: Dict[str, List[Dict[str, Any]]] = {}

    for f_i, fam in enumerate(CAMERA_FAMILIES):
        tr_seqs.extend(_project_rallies_v3(train_r, fam, seed=1000 + f_i * 17, add_noise=True, p_drop_court=0.35))
        va_seqs.extend(_project_rallies_v3(val_r, fam, seed=2000 + f_i * 17, add_noise=False, p_drop_court=0.35))
        te_with_court[fam] = _project_rallies_v3(test_r, fam, seed=3000 + f_i * 17, add_noise=False, force_court=True)
        te_no_court[fam] = _project_rallies_v3(test_r, fam, seed=3000 + f_i * 17, add_noise=False, force_court=False)

    X_tr, y_tr, _ = _flatten(tr_seqs)
    X_va, y_va, srv_va = _flatten(va_seqs)
    print(f"Train strokes: {len(X_tr)} | Val strokes: {len(X_va)} | dim={X_tr.shape[1]}", flush=True)

    # 1. Train V3 HistGradientBoosting
    t_hgb = time.perf_counter()
    sw_tr = compute_sample_weight("balanced", y_tr)
    hgb = HistGradientBoostingClassifier(
        max_iter=450,
        max_leaf_nodes=63,
        learning_rate=0.05,
        min_samples_leaf=24,
        l2_regularization=0.1,
        random_state=42,
    )
    hgb.fit(X_tr, y_tr, sample_weight=sw_tr)
    p_va_hgb = np.asarray(hgb.predict_proba(X_va), dtype=np.float64)
    va_hgb_res = _eval_probs(p_va_hgb, y_va, srv_va)
    print(f"V3 HGB ({time.perf_counter()-t_hgb:.1f}s) | val acc={va_hgb_res['accuracy']:.4f} f1={va_hgb_res['macro_f1']:.4f}", flush=True)

    hgb_path = default_v3_shot_model_path()
    hgb_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": hgb,
            "classes": list(SHOT_CLASSES),
            "feature_names": list(V3_SHOT_FEATURE_NAMES),
            "model_name": "HGB_v3",
        },
        str(hgb_path),
    )

    # 2. Train ShotSeqNetV3 (BiGRU + Residual Multi-Head Self-Attention)
    import torch
    import torch.nn as nn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    seq_model = build_v3_shot_seq_net(in_dim=len(V3_SHOT_FEATURE_NAMES), hidden_dim=128, num_classes=len(SHOT_CLASSES), dropout=0.25).to(device)
    mean_v = X_tr.mean(axis=0).astype(np.float32)
    std_v = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
    seq_model.feat_mean.copy_(torch.from_numpy(mean_v).to(device))
    seq_model.feat_std.copy_(torch.from_numpy(std_v).to(device))

    cls_counts = np.bincount(y_tr, minlength=len(SHOT_CLASSES)).astype(np.float32)
    cls_w = (cls_counts.sum() / np.maximum(1.0, cls_counts * len(SHOT_CLASSES))) ** 0.45
    cls_w = cls_w / cls_w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(cls_w).to(device), label_smoothing=0.04, ignore_index=-100)
    opt = torch.optim.AdamW(seq_model.parameters(), lr=1.6e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Sort train sequences by length buckets for fast padded batching
    tr_order_seqs = list(tr_seqs)
    best_f1 = -1.0
    best_sd = None
    best_ep = 0
    bs = 64

    for ep in range(1, args.epochs + 1):
        seq_model.train()
        ep_rng = np.random.default_rng(500 + ep)
        perm = ep_rng.permutation(len(tr_order_seqs))
        ep_loss = 0.0
        n_batches = 0
        for s_i in range(0, len(perm), bs):
            batch = [tr_order_seqs[k] for k in perm[s_i : s_i + bs]]
            lens = [len(b["X"]) for b in batch]
            max_t = max(lens)
            bx = np.zeros((len(batch), max_t, X_tr.shape[1]), dtype=np.float32)
            by = np.full((len(batch), max_t), -100, dtype=np.int64)
            for bi, b in enumerate(batch):
                L = len(b["X"])
                bx[bi, :L] = b["X"]
                by[bi, :L] = b["y"]
            tx = torch.from_numpy(bx).to(device)
            ty = torch.from_numpy(by).to(device)
            tl = torch.tensor(lens, dtype=torch.long)
            logits = seq_model(tx, tl)
            loss = crit(logits.reshape(-1, len(SHOT_CLASSES)), ty.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(seq_model.parameters(), 1.5)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        va_logits = _predict_seq_logits(seq_model, va_seqs, device)
        va_res = _eval_probs(_softmax(va_logits), y_va, srv_va)
        if va_res["macro_f1"] > best_f1:
            best_f1 = va_res["macro_f1"]
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in seq_model.state_dict().items()}
        if ep == 1 or ep % 4 == 0 or ep == best_ep:
            print(f"Epoch {ep:02d}/{args.epochs} | loss={ep_loss/max(1,n_batches):.4f} | val acc={va_res['accuracy']:.4f} f1={va_res['macro_f1']:.4f}", flush=True)

    assert best_sd is not None
    seq_model.load_state_dict(best_sd)
    va_logits = _predict_seq_logits(seq_model, va_seqs, device)
    temp = _fit_temperature(va_logits, y_va)
    p_va_seq = _softmax(va_logits / temp)

    best_w = 0.70
    best_ens_f1 = -1.0
    for w in np.linspace(0.3, 0.95, 14):
        res_w = _eval_probs(w * p_va_seq + (1.0 - w) * p_va_hgb, y_va, srv_va)
        if res_w["macro_f1"] > best_ens_f1:
            best_ens_f1 = res_w["macro_f1"]
            best_w = float(round(w, 2))

    seq_path = default_v3_shot_seq_model_path()
    torch.save(
        {
            "state_dict": best_sd,
            "arch": "v3_bigru_attn",
            "model_name": "ShotSeqNetV3",
            "classes": list(SHOT_CLASSES),
            "feature_names": list(V3_SHOT_FEATURE_NAMES),
            "in_dim": len(V3_SHOT_FEATURE_NAMES),
            "hidden_dim": 128,
            "temperature": temp,
            "ensemble_seq_weight": best_w,
            "best_epoch": best_ep,
            "val_macro_f1": round(best_ens_f1, 4),
        },
        str(seq_path),
    )
    print(f"Saved ShotSeqNetV3 (best_ep={best_ep}, temp={temp}, w={best_w}, val_ens_f1={best_ens_f1:.4f})", flush=True)

    # 3. Held-out test evaluation (with_court_m=True and False across all 4 camera families)
    def eval_split_dict(d: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        by_fam: Dict[str, Any] = {}
        all_p_ens, all_p_seq, all_p_hgb, all_y, all_srv = [], [], [], [], []
        for fam in CAMERA_FAMILIES:
            seqs = d[fam]
            Xf, yf, srvf = _flatten(seqs)
            ph = np.asarray(hgb.predict_proba(Xf), dtype=np.float64)
            ps = _softmax(_predict_seq_logits(seq_model, seqs, device) / temp)
            pe = best_w * ps + (1.0 - best_w) * ph
            by_fam[fam] = _eval_probs(pe, yf, srvf)
            all_p_ens.append(pe)
            all_p_seq.append(ps)
            all_p_hgb.append(ph)
            all_y.append(yf)
            all_srv.append(srvf)
        yy = np.concatenate(all_y)
        ss = np.concatenate(all_srv)
        return {
            "overall_ensemble": _eval_probs(np.vstack(all_p_ens), yy, ss),
            "overall_seq": _eval_probs(np.vstack(all_p_seq), yy, ss),
            "overall_hgb": _eval_probs(np.vstack(all_p_hgb), yy, ss),
            "by_family": by_fam,
        }

    res_with_court = eval_split_dict(te_with_court)
    res_no_court = eval_split_dict(te_no_court)
    print(f"TEST with_court_m=True : ens acc={res_with_court['overall_ensemble']['accuracy']:.4f} f1={res_with_court['overall_ensemble']['macro_f1']:.4f}", flush=True)
    print(f"TEST with_court_m=False: ens acc={res_no_court['overall_ensemble']['accuracy']:.4f} f1={res_no_court['overall_ensemble']['macro_f1']:.4f}", flush=True)

    # 4. Train V3 PlayerMotionNet (hidden=96)
    print("Training PlayerMotionNetV3 (hidden=96)...", flush=True)
    motion_res = _train_motion_v3(train_r, val_r, test_r, default_v3_motion_model_path())
    print(f"TEST motion V3: uncond={motion_res['uncond_mae_m']}m ({motion_res['uncond_within_1m']*100:.1f}%<=1m) | cond={motion_res['cond_mae_m']}m ({motion_res['cond_within_1m']*100:.1f}%<=1m)", flush=True)

    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_type": "dữ liệu bảng tọa độ thật ShuttleSet (chiếu 3D pinhole 4 góc máy)",
        "split_matches": {"train": len(tr_ids), "val": len(va_ids), "test": len(te_ids)},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "shot_v3": {
            "in_dim": len(V3_SHOT_FEATURE_NAMES),
            "best_epoch": best_ep,
            "temperature": temp,
            "ensemble_seq_weight": best_w,
            "hgb_weights_kb": round(hgb_path.stat().st_size / 1024.0, 1),
            "seq_weights_kb": round(seq_path.stat().st_size / 1024.0, 1),
            "with_court_m": res_with_court,
            "without_court_m": res_no_court,
        },
        "motion_v3": motion_res,
    }
    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved V3 metrics -> {out_p} ({report['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
