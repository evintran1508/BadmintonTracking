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

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ai_core.player_motion import (
    MOTION_IN_DIM,
    build_player_motion_net,
    canonicalize_motion_inputs,
)
from scripts.train_shot_classifier import _estimate_fps, _p2m, _safe_float, load_homography_map


def _canonical_target(
    next_m: Tuple[float, float],
    side_sign: float,
    court_width_m: float = 6.1,
    court_length_m: float = 13.4,
) -> Tuple[float, float]:
    half_w = court_width_m * 0.5
    net_y = court_length_m * 0.5
    tu_x = (side_sign * (float(next_m[0]) - half_w)) / half_w
    tu_y = (side_sign * (float(next_m[1]) - net_y)) / net_y
    return tu_x, tu_y


def load_motion_transitions(
    dataset_dir: pathlib.Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Extract real BWF player movement transitions from ShuttleSet:
      - Recovery transitions: hitter(i) -> opp(i+1), unconditional (has_target=0)
      - Intercept transitions: opp(i) -> hitter(i+1), emitted both unconditional (0) & shuttle-conditioned (1)
    Returns (X, y_du, prev_m, next_m, vel_m, dt_arr, is_cond_arr, groups, match_ids).
    """
    set_dir = dataset_dir / "set"
    h_map = load_homography_map(dataset_dir)

    X_list: List[np.ndarray] = []
    y_du_list: List[Tuple[float, float]] = []
    prev_list: List[Tuple[float, float]] = []
    next_list: List[Tuple[float, float]] = []
    vel_list: List[Tuple[float, float]] = []
    dt_list: List[float] = []
    has_vel_list: List[bool] = []
    cond_list: List[bool] = []
    groups: List[str] = []

    def _add_sample(
        match_id: str,
        prev_m: Tuple[float, float],
        next_m: Tuple[float, float],
        vel_mps: Optional[Tuple[float, float]],
        dt_sec: float,
        target_m: Optional[Tuple[float, float]],
    ) -> None:
        # Skip rare gross mis-clicks (> 8.5 m/s sustained movement)
        if math.hypot(next_m[0] - prev_m[0], next_m[1] - prev_m[1]) / max(0.05, dt_sec) > 8.5:
            return
        feats, side_sign = canonicalize_motion_inputs(prev_m, vel_mps, dt_sec, target_m=target_m)
        nxt_ux, nxt_uy = _canonical_target(next_m, side_sign)
        du_x = nxt_ux - float(feats[0])
        du_y = nxt_uy - float(feats[1])

        X_list.append(feats)
        y_du_list.append((du_x, du_y))
        prev_list.append(prev_m)
        next_list.append(next_m)
        vel_list.append(vel_mps if vel_mps is not None else (0.0, 0.0))
        has_vel_list.append(vel_mps is not None)
        dt_list.append(dt_sec)
        cond_list.append(target_m is not None)
        groups.append(match_id)

    for match_dir in sorted(p for p in set_dir.iterdir() if p.is_dir()):
        H = h_map.get(match_dir.name)
        if H is None:
            continue
        for set_csv in sorted(match_dir.glob("set*.csv")):
            with set_csv.open(encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            fps = _estimate_fps(rows)

            grouped: Dict[str, List[Dict[str, str]]] = {}
            for row in rows:
                rid = (row.get("rally") or "").strip()
                if rid:
                    grouped.setdefault(rid, []).append(row)

            for r_rows in grouped.values():
                if len(r_rows) < 2:
                    continue
                for i in range(len(r_rows) - 1):
                    r = r_rows[i]
                    nxt = r_rows[i + 1]
                    f0 = _safe_float(r.get("frame_num"))
                    f1 = _safe_float(nxt.get("frame_num"))
                    if f0 is None or f1 is None:
                        continue
                    dt_sec = (f1 - f0) / fps
                    if not (0.15 <= dt_sec <= 2.4):
                        continue

                    plr_i = _p2m(H, r.get("player_location_x"), r.get("player_location_y"))
                    opp_i = _p2m(H, r.get("opponent_location_x"), r.get("opponent_location_y"))
                    plr_n = _p2m(H, nxt.get("player_location_x"), nxt.get("player_location_y"))
                    opp_n = _p2m(H, nxt.get("opponent_location_x"), nxt.get("opponent_location_y"))
                    land_i = _p2m(H, r.get("landing_x"), r.get("landing_y"))

                    vel_hitter: Optional[Tuple[float, float]] = None
                    vel_receiver: Optional[Tuple[float, float]] = None
                    if i > 0:
                        prv = r_rows[i - 1]
                        fp = _safe_float(prv.get("frame_num"))
                        if fp is not None:
                            dt_p = (f0 - fp) / fps
                            if 0.15 <= dt_p <= 2.4:
                                opp_p = _p2m(H, prv.get("opponent_location_x"), prv.get("opponent_location_y"))
                                plr_p = _p2m(H, prv.get("player_location_x"), prv.get("player_location_y"))
                                if opp_p is not None and plr_i is not None:
                                    vel_hitter = ((plr_i[0] - opp_p[0]) / dt_p, (plr_i[1] - opp_p[1]) / dt_p)
                                if plr_p is not None and opp_i is not None:
                                    vel_receiver = ((opp_i[0] - plr_p[0]) / dt_p, (opp_i[1] - plr_p[1]) / dt_p)

                    # Transition A: hitter i recovers to base (becomes opponent at i+1)
                    if plr_i is not None and opp_n is not None and ((plr_i[1] < 6.7) == (opp_n[1] < 6.7)):
                        _add_sample(match_dir.name, plr_i, opp_n, vel_hitter, dt_sec, None)

                    # Transition B: receiver i moves to intercept (becomes hitter at i+1)
                    if opp_i is not None and plr_n is not None and ((opp_i[1] < 6.7) == (plr_n[1] < 6.7)):
                        _add_sample(match_dir.name, opp_i, plr_n, vel_receiver, dt_sec, None)
                        if land_i is not None and ((land_i[1] < 6.7) == (opp_i[1] < 6.7)):
                            _add_sample(match_dir.name, opp_i, plr_n, vel_receiver, dt_sec, land_i)

    return (
        np.vstack(X_list),
        np.array(y_du_list, dtype=np.float32),
        np.array(prev_list, dtype=np.float32),
        np.array(next_list, dtype=np.float32),
        np.array(vel_list, dtype=np.float32),
        np.array(has_vel_list, dtype=bool),
        np.array(dt_list, dtype=np.float32),
        np.array(cond_list, dtype=bool),
        np.array(groups),
        sorted(set(groups)),
    )


def _eval_errors(pred_m: np.ndarray, gt_m: np.ndarray) -> Dict[str, float]:
    errs = np.linalg.norm(pred_m - gt_m, axis=1)
    return {
        "mean_error_m": round(float(np.mean(errs)), 4),
        "median_error_m": round(float(np.median(errs)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(errs ** 2))), 4),
        "within_1m_rate": round(float(np.mean(errs <= 1.0)), 4),
        "samples": int(len(errs)),
    }


def _damped_const_vel_pred(prev_m: np.ndarray, vel_m: np.ndarray, has_vel: np.ndarray, dt_arr: np.ndarray) -> np.ndarray:
    """Mirror current ai_core/players.py damped constant-velocity extrapolation (damp=0.85 per step)."""
    out = prev_m.copy()
    for i in range(len(prev_m)):
        if not has_vel[i]:
            continue
        dt_s = float(dt_arr[i])
        steps = max(1.0, dt_s * 30.0)
        damp = 0.85 ** min(steps, 8.0)
        dx = float(vel_m[i, 0]) * dt_s * damp
        dy = float(vel_m[i, 1]) * dt_s * damp
        norm = math.hypot(dx, dy)
        if norm > 2.2:
            dx *= 2.2 / norm
            dy *= 2.2 / norm
        out[i, 0] += dx
        out[i, 1] += dy
    return out


def _unscale_pred_m(X: np.ndarray, du: np.ndarray, prev_m: np.ndarray) -> np.ndarray:
    half_w = 3.05
    net_y = 6.7
    side_sign = np.where(prev_m[:, 1] >= net_y, 1.0, -1.0)
    pred_ux = X[:, 0] + du[:, 0]
    pred_uy = X[:, 1] + du[:, 1]
    px = half_w + side_sign * pred_ux * half_w
    py = net_y + side_sign * pred_uy * net_y
    return np.stack([px, py], axis=1)


def train_and_evaluate(
    dataset_dir: pathlib.Path,
    out_model: pathlib.Path,
    out_metrics: pathlib.Path,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 2e-3,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    X, y_du, prev_m, next_m, vel_m, has_vel, dt_arr, is_cond, groups, match_ids = load_motion_transitions(dataset_dir)
    rng = np.random.default_rng(seed)
    shuffled = list(match_ids)
    rng.shuffle(shuffled)

    # Exact same match split as train_shot_classifier.py (seed=42)
    n_matches = len(shuffled)
    n_test = max(1, round(n_matches * 0.16))
    n_val = max(1, round(n_matches * 0.16))
    test_matches = set(shuffled[:n_test])
    val_matches = set(shuffled[n_test : n_test + n_val])
    train_matches = set(shuffled[n_test + n_val :])

    tr_mask = np.isin(groups, list(train_matches))
    va_mask = np.isin(groups, list(val_matches))
    te_mask = np.isin(groups, list(test_matches))

    print(
        f"Loaded {len(X)} real BWF motion transitions "
        f"({int(tr_mask.sum())} train / {int(va_mask.sum())} val / {int(te_mask.sum())} test).",
        flush=True,
    )

    torch.manual_seed(seed)
    model = build_player_motion_net(in_dim=MOTION_IN_DIM, hidden_dim=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    scale_vec = torch.tensor([3.05, 6.7], dtype=torch.float32)
    X_tr_t = torch.from_numpy(X[tr_mask])
    y_tr_t = torch.from_numpy(y_du[tr_mask])
    X_va_t = torch.from_numpy(X[va_mask])
    y_va_m = next_m[va_mask]
    X_va_np = X[va_mask]
    prev_va_np = prev_m[va_mask]

    best_val_err = 1e9
    best_epoch = 0
    best_sd: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()

    n_tr = X_tr_t.size(0)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            out = model(xb)
            pred_du = out[:, :2]
            log_sig = out[:, 2:3]
            err_m = (pred_du - yb) * scale_vec
            sq_err = (err_m ** 2).sum(dim=-1, keepdim=True)
            var = torch.exp(2.0 * log_sig)
            nll = 0.5 * (sq_err / var + 2.0 * log_sig).mean()
            huber = F.smooth_l1_loss(err_m, torch.zeros_like(err_m), beta=0.45)
            loss = 0.35 * nll + huber
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            va_out = model(X_va_t).numpy()
        va_pred_m = _unscale_pred_m(X_va_np, va_out[:, :2], prev_va_np)
        va_err = float(np.mean(np.linalg.norm(va_pred_m - y_va_m, axis=1)))
        if va_err < best_val_err:
            best_val_err = va_err
            best_epoch = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs):
            print(f"  [PlayerMotionNet ep {ep:02d}/{epochs}] loss={ep_loss/max(1,n_b):.4f} val_mean_err={va_err:.4f}m", flush=True)

    train_sec = round(time.perf_counter() - t0, 2)
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    with torch.inference_mode():
        te_out = model(torch.from_numpy(X[te_mask])).numpy()
    te_pred_m = _unscale_pred_m(X[te_mask], te_out[:, :2], prev_m[te_mask])
    te_gt_m = next_m[te_mask]
    te_prev_m = prev_m[te_mask]
    te_vel_m = vel_m[te_mask]
    te_hvel = has_vel[te_mask]
    te_dt = dt_arr[te_mask]
    te_cond = is_cond[te_mask]

    uncond_sel = ~te_cond
    cond_sel = te_cond

    te_cv_pred = _damped_const_vel_pred(te_prev_m, te_vel_m, te_hvel, te_dt)

    metrics = {
        "run_id": "training_run_1b_player_motion_net",
        "dataset": "ShuttleSet (human-annotated BWF singles matches, MIT license)",
        "evaluation_scope": "Player footwork transitions in court meters on held-out BWF matches (NOT pixel tracking ID-switch metric)",
        "seed": seed,
        "split": {
            "total_matches": n_matches,
            "train_matches": len(train_matches),
            "val_matches": len(val_matches),
            "test_matches": len(test_matches),
            "train_transitions": int(tr_mask.sum()),
            "val_transitions": int(va_mask.sum()),
            "test_transitions": int(te_mask.sum()),
        },
        "training": {
            "best_epoch": best_epoch,
            "best_val_mean_error_m": round(best_val_err, 4),
            "train_sec": train_sec,
        },
        "unconditional_tracker_prior_on_test": {
            "static_hold_baseline": _eval_errors(te_prev_m[uncond_sel], te_gt_m[uncond_sel]),
            "damped_const_vel_baseline": _eval_errors(te_cv_pred[uncond_sel], te_gt_m[uncond_sel]),
            "player_motion_net": _eval_errors(te_pred_m[uncond_sel], te_gt_m[uncond_sel]),
        },
        "shuttle_conditioned_intercept_on_test": {
            "static_hold_baseline": _eval_errors(te_prev_m[cond_sel], te_gt_m[cond_sel]),
            "damped_const_vel_baseline": _eval_errors(te_cv_pred[cond_sel], te_gt_m[cond_sel]),
            "player_motion_net": _eval_errors(te_pred_m[cond_sel], te_gt_m[cond_sel]),
        },
        "test_match_ids": sorted(test_matches),
    }

    out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": "PlayerMotionNet_v1",
            "dataset": "ShuttleSet (wywyWang/CoachAI-Projects, MIT)",
            "trained_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "metrics": {
                "uncond_mean_error_m": metrics["unconditional_tracker_prior_on_test"]["player_motion_net"]["mean_error_m"],
                "cond_mean_error_m": metrics["shuttle_conditioned_intercept_on_test"]["player_motion_net"]["mean_error_m"],
            },
        },
        str(out_model),
    )
    metrics["model_size_bytes"] = out_model.stat().st_size

    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    u = metrics["unconditional_tracker_prior_on_test"]
    c = metrics["shuttle_conditioned_intercept_on_test"]
    print(f"\nSaved PlayerMotionNet: {out_model} ({out_model.stat().st_size / 1024:.1f} KB)")
    print("Unconditional tracker prior (held-out BWF test):")
    print(f"  Static hold:      mean={u['static_hold_baseline']['mean_error_m']:.3f}m median={u['static_hold_baseline']['median_error_m']:.3f}m <=1m={u['static_hold_baseline']['within_1m_rate']*100:.1f}%")
    print(f"  Damped const-vel: mean={u['damped_const_vel_baseline']['mean_error_m']:.3f}m median={u['damped_const_vel_baseline']['median_error_m']:.3f}m <=1m={u['damped_const_vel_baseline']['within_1m_rate']*100:.1f}%")
    print(f"  PlayerMotionNet:  mean={u['player_motion_net']['mean_error_m']:.3f}m median={u['player_motion_net']['median_error_m']:.3f}m <=1m={u['player_motion_net']['within_1m_rate']*100:.1f}%")
    print("Shuttle-conditioned intercept (held-out BWF test):")
    print(f"  Static hold:      mean={c['static_hold_baseline']['mean_error_m']:.3f}m <=1m={c['static_hold_baseline']['within_1m_rate']*100:.1f}%")
    print(f"  PlayerMotionNet:  mean={c['player_motion_net']['mean_error_m']:.3f}m <=1m={c['player_motion_net']['within_1m_rate']*100:.1f}%")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Run #1B: PlayerMotionNet on real ShuttleSet footwork.")
    parser.add_argument("--dataset-dir", default="data/shuttleset")
    parser.add_argument("--out-model", default="weights/player_motion_net_v1.pt")
    parser.add_argument("--out-metrics", default="eval/player_motion_metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    train_and_evaluate(
        pathlib.Path(args.dataset_dir),
        pathlib.Path(args.out_model),
        pathlib.Path(args.out_metrics),
        seed=args.seed,
        epochs=args.epochs,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
