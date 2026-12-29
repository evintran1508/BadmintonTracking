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
import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ai_core.shot_classifier import (
    FEATURE_NAMES,
    SHOT_CLASSES,
    build_shot_seq_net,
    extract_shot_features,
)
from ai_core.shots import _classify_shot_type

SHUTTLESET_TO_SMASHLOG: Dict[str, str] = {
    "發短球": "Serve",
    "發長球": "Serve",
    "殺球": "Smash",
    "點扣": "Smash",
    "長球": "Clear",
    "切球": "Drop",
    "過度切球": "Drop",
    "挑球": "Lift",
    "防守回挑": "Lift",
    "平球": "Drive",
    "小平球": "Drive",
    "後場抽平球": "Drive",
    "防守回抽": "Drive",
    "推球": "Drive",
    "撲球": "Drive",
    "放小球": "Net",
    "擋小球": "Net",
    "勾球": "Net",
}

NON_SERVE_CLASSES: List[str] = [c for c in SHOT_CLASSES if c != "Serve"]


def _time_to_sec(raw: Optional[str]) -> Optional[float]:
    parts = (raw or "").strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None


def _estimate_fps(rows: List[Dict[str, str]]) -> float:
    if len(rows) > 10:
        t0 = _time_to_sec(rows[0].get("time"))
        t1 = _time_to_sec(rows[-1].get("time"))
        try:
            f0 = float(rows[0]["frame_num"])
            f1 = float(rows[-1]["frame_num"])
            if t0 is not None and t1 is not None and (t1 - t0) > 60.0:
                est = (f1 - f0) / (t1 - t0)
                for snap in (25.0, 30.0, 50.0, 60.0):
                    if abs(est - snap) < 3.0:
                        return snap
        except (ValueError, KeyError, TypeError):
            pass
    return 30.0


def load_homography_map(dataset_dir: pathlib.Path) -> Dict[str, np.ndarray]:
    h_csv = dataset_dir / "set" / "homography.csv"
    if not h_csv.exists():
        raise FileNotFoundError(f"Missing ShuttleSet homography.csv at {h_csv}")
    h_map: Dict[str, np.ndarray] = {}
    dst = np.array([[0.0, 0.0], [6.1, 0.0], [0.0, 13.4], [6.1, 13.4]], dtype=np.float64)
    with h_csv.open(encoding="utf-8-sig") as fh:
        for hr in csv.DictReader(fh):
            try:
                corners = np.array(
                    [
                        [float(hr["upleft_x"]), float(hr["upleft_y"])],
                        [float(hr["upright_x"]), float(hr["upright_y"])],
                        [float(hr["downleft_x"]), float(hr["downleft_y"])],
                        [float(hr["downright_x"]), float(hr["downright_y"])],
                    ],
                    dtype=np.float64,
                )
                H, _ = cv2.findHomography(corners, dst)
                if H is not None:
                    h_map[hr["video"].strip()] = H
            except (ValueError, KeyError):
                continue
    return h_map


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or str(val).strip() == "":
            return None
        v = float(val)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def _p2m(H: np.ndarray, x_val: Any, y_val: Any) -> Optional[Tuple[float, float]]:
    x = _safe_float(x_val)
    y = _safe_float(y_val)
    if x is None or y is None:
        return None
    v = H @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(float(v[2])) < 1e-6:
        return None
    xm, ym = float(v[0] / v[2]), float(v[1] / v[2])
    if not (-2.0 <= xm <= 8.1 and -2.0 <= ym <= 15.4):
        return None
    return xm, ym


def load_shuttleset_rallies(
    dataset_dir: pathlib.Path,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse real human-annotated ShuttleSet rallies into 26D sequences (with foot-projected aug view)."""
    set_dir = dataset_dir / "set"
    h_map = load_homography_map(dataset_dir)
    class_to_idx = {c: i for i, c in enumerate(SHOT_CLASSES)}
    rallies_out: List[Dict[str, Any]] = []
    match_ids_seen: set[str] = set()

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
                if not rid:
                    continue
                if rid not in grouped:
                    grouped[rid] = []
                    order.append(rid)
                grouped[rid].append(row)

            for rid in order:
                r_rows = grouped[rid]
                if len(r_rows) < 2:
                    continue
                feats_exact: List[np.ndarray] = []
                feats_foot: List[np.ndarray] = []
                feats_no_opp: List[np.ndarray] = []
                labels: List[int] = []
                allow_serve: List[bool] = []
                raw_baselines: List[Dict[str, Any]] = []

                prev_exact: Optional[Tuple[Tuple[float, float], Tuple[float, float], float, bool]] = None
                prev_foot: Optional[Tuple[Tuple[float, float], Tuple[float, float], float, bool]] = None

                for i in range(len(r_rows) - 1):
                    r = r_rows[i]
                    nxt = r_rows[i + 1]
                    raw_type = (r.get("type") or "").strip()
                    label = SHUTTLESET_TO_SMASHLOG.get(raw_type)
                    if label is None:
                        prev_exact = None
                        prev_foot = None
                        continue

                    br_f = _safe_float(r.get("ball_round"))
                    is_serve_type = raw_type in ("發短球", "發長球")
                    is_first = is_serve_type or (br_f is not None and int(round(br_f)) == 1)

                    hh_str = (r.get("hit_height") or "").strip().replace(".0", "")
                    if hh_str in ("1", "2"):
                        is_overhead = hh_str == "1"
                    elif is_first:
                        is_overhead = False
                    else:
                        prev_exact = None
                        prev_foot = None
                        continue

                    f0 = _safe_float(r.get("frame_num"))
                    f1 = _safe_float(nxt.get("frame_num"))
                    if f0 is None or f1 is None:
                        prev_exact = None
                        prev_foot = None
                        continue
                    dt_sec = (f1 - f0) / fps
                    if not (0.15 <= dt_sec <= 2.6):
                        prev_exact = None
                        prev_foot = None
                        continue

                    plr_m = _p2m(H, r.get("player_location_x"), r.get("player_location_y"))
                    opp_m = _p2m(H, r.get("opponent_location_x"), r.get("opponent_location_y"))
                    nxt_plr_m = _p2m(H, nxt.get("player_location_x"), nxt.get("player_location_y"))

                    hit_m = _p2m(H, r.get("hit_x"), r.get("hit_y"))
                    if hit_m is None and is_first:
                        hit_m = plr_m
                    land_m = _p2m(H, r.get("landing_x"), r.get("landing_y"))
                    if land_m is None:
                        land_m = _p2m(H, nxt.get("hit_x"), nxt.get("hit_y"))

                    if hit_m is None or land_m is None:
                        prev_exact = None
                        prev_foot = None
                        continue
                    # Drop misannotated same-side clicks
                    if (hit_m[1] < 6.7) == (land_m[1] < 6.7):
                        prev_exact = None
                        prev_foot = None
                        continue

                    from_foot = plr_m if plr_m is not None else hit_m
                    if nxt_plr_m is not None and abs(land_m[0] - nxt_plr_m[0]) <= 2.0:
                        to_foot = (land_m[0], nxt_plr_m[1])
                    elif nxt_plr_m is not None:
                        to_foot = nxt_plr_m
                    else:
                        to_foot = land_m
                    if (from_foot[1] < 6.7) == (to_foot[1] < 6.7):
                        from_foot, to_foot = hit_m, land_m

                    s_idx = len(labels)
                    f_ex = extract_shot_features(
                        from_m=hit_m,
                        to_m=land_m,
                        flight_sec=dt_sec,
                        is_overhead=is_overhead,
                        court_width_m=6.1,
                        court_length_m=13.4,
                        prev_from_m=prev_exact[0] if prev_exact else None,
                        prev_to_m=prev_exact[1] if prev_exact else None,
                        prev_flight_sec=prev_exact[2] if prev_exact else None,
                        prev_is_overhead=prev_exact[3] if prev_exact else None,
                        is_first_in_rally=is_first,
                        shot_index_in_rally=s_idx,
                        hitter_m=plr_m if plr_m is not None else hit_m,
                        opp_m=opp_m,
                    )
                    f_ft = extract_shot_features(
                        from_m=from_foot,
                        to_m=to_foot,
                        flight_sec=dt_sec,
                        is_overhead=is_overhead,
                        court_width_m=6.1,
                        court_length_m=13.4,
                        prev_from_m=prev_foot[0] if prev_foot else None,
                        prev_to_m=prev_foot[1] if prev_foot else None,
                        prev_flight_sec=prev_foot[2] if prev_foot else None,
                        prev_is_overhead=prev_foot[3] if prev_foot else None,
                        is_first_in_rally=is_first,
                        shot_index_in_rally=s_idx,
                        hitter_m=from_foot,
                        opp_m=opp_m,
                    )
                    f_no = extract_shot_features(
                        from_m=from_foot,
                        to_m=to_foot,
                        flight_sec=dt_sec,
                        is_overhead=is_overhead,
                        court_width_m=6.1,
                        court_length_m=13.4,
                        prev_from_m=prev_foot[0] if prev_foot else None,
                        prev_to_m=prev_foot[1] if prev_foot else None,
                        prev_flight_sec=prev_foot[2] if prev_foot else None,
                        prev_is_overhead=prev_foot[3] if prev_foot else None,
                        is_first_in_rally=is_first,
                        shot_index_in_rally=s_idx,
                        hitter_m=from_foot,
                        opp_m=None,
                    )

                    feats_exact.append(f_ex)
                    feats_foot.append(f_ft)
                    feats_no_opp.append(f_no)
                    labels.append(class_to_idx[label])
                    allow_serve.append(is_first)
                    raw_baselines.append(
                        {
                            "is_first": is_first,
                            "from_m": hit_m,
                            "to_m": land_m,
                            "flight_sec": dt_sec,
                            "is_overhead": is_overhead,
                            "avg_kmh": (math.hypot(land_m[0] - hit_m[0], land_m[1] - hit_m[1]) / dt_sec) * 3.6,
                        }
                    )
                    prev_exact = (hit_m, land_m, dt_sec, is_overhead)
                    prev_foot = (from_foot, to_foot, dt_sec, is_overhead)

                if labels:
                    match_ids_seen.add(match_dir.name)
                    rallies_out.append(
                        {
                            "match_id": match_dir.name,
                            "X_exact": np.vstack(feats_exact),
                            "X_foot": np.vstack(feats_foot),
                            "X_no_opp": np.vstack(feats_no_opp),
                            "y": np.array(labels, dtype=np.int64),
                            "allow_serve": allow_serve,
                            "raw": raw_baselines,
                        }
                    )

    return rallies_out, sorted(match_ids_seen)


def _flatten_rallies(rallies: List[Dict[str, Any]], key: str = "X_exact") -> Tuple[np.ndarray, np.ndarray, List[bool], List[Dict[str, Any]]]:
    Xs = [r[key] for r in rallies]
    ys = [r["y"] for r in rallies]
    masks: List[bool] = []
    raws: List[Dict[str, Any]] = []
    for r in rallies:
        masks.extend(r["allow_serve"])
        raws.extend(r["raw"])
    return np.vstack(Xs), np.concatenate(ys), masks, raws


def _mask_probs_serve(probs: np.ndarray, allow_serve_flat: List[bool]) -> np.ndarray:
    p = probs.copy()
    serve_idx = SHOT_CLASSES.index("Serve")
    for i, allow in enumerate(allow_serve_flat):
        if not allow:
            p[i, serve_idx] = 0.0
    row_sums = np.maximum(1e-9, p.sum(axis=1, keepdims=True))
    return p / row_sums


def _non_serve_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    serve_idx = SHOT_CLASSES.index("Serve")
    mask = y_true != serve_idx
    ns_labels = [i for i, c in enumerate(SHOT_CLASSES) if c != "Serve"]
    yt = y_true[mask]
    yp = y_pred[mask]
    return {
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, labels=ns_labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(yt, yp, labels=ns_labels, average="weighted", zero_division=0)), 4),
        "samples": int(len(yt)),
    }


def _train_shot_seq_net(
    train_rallies: List[Dict[str, Any]],
    val_rallies: List[Dict[str, Any]],
    seed: int = 42,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    hidden_dim: int = 96,
) -> Tuple[Any, Dict[str, Any]]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    X_tr_flat = np.vstack([r["X_exact"] for r in train_rallies])
    y_tr_flat = np.concatenate([r["y"] for r in train_rallies])
    feat_mean = X_tr_flat.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(1e-3, X_tr_flat.std(axis=0)).astype(np.float32)

    class_counts = np.bincount(y_tr_flat, minlength=len(SHOT_CLASSES)).astype(np.float64)
    inv_w = np.sqrt(class_counts.sum() / np.maximum(1.0, class_counts * len(SHOT_CLASSES)))
    inv_w = (inv_w / np.mean(inv_w)).astype(np.float32)

    model = build_shot_seq_net(in_dim=len(FEATURE_NAMES), hidden_dim=hidden_dim, num_classes=len(SHOT_CLASSES), dropout=0.15)
    with torch.no_grad():
        model.feat_mean.copy_(torch.from_numpy(feat_mean))
        model.feat_std.copy_(torch.from_numpy(feat_std))

    criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(inv_w),
        ignore_index=-100,
        label_smoothing=0.02,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    def _predict_rallies_probs(r_list: List[Dict[str, Any]], view: str = "X_exact") -> np.ndarray:
        model.eval()
        out_probs: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(r_list), 128):
                batch = r_list[start : start + 128]
                lens = [len(r["y"]) for r in batch]
                max_t = max(lens)
                xb = torch.zeros((len(batch), max_t, len(FEATURE_NAMES)), dtype=torch.float32)
                for bi, r in enumerate(batch):
                    xb[bi, : lens[bi]] = torch.from_numpy(r[view])
                logits = model(xb, torch.tensor(lens, dtype=torch.long))
                probs = torch.softmax(logits, dim=-1).numpy()
                for bi, tl in enumerate(lens):
                    out_probs.append(probs[bi, :tl])
        return np.vstack(out_probs)

    _, y_val_flat, val_mask, _ = _flatten_rallies(val_rallies, "X_exact")
    best_val_f1 = -1.0
    best_epoch = 0
    best_sd: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_rallies))
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [train_rallies[int(i)] for i in idxs]
            lens = [len(r["y"]) for r in batch]
            max_t = max(lens)
            xb = np.zeros((len(batch), max_t, len(FEATURE_NAMES)), dtype=np.float32)
            yb = np.full((len(batch), max_t), -100, dtype=np.int64)
            for bi, r in enumerate(batch):
                p_aug = rng.random()
                if p_aug < 0.15:
                    src = r["X_no_opp"]
                elif p_aug < 0.45:
                    src = r["X_foot"]
                else:
                    src = r["X_exact"]
                tl = lens[bi]
                xb[bi, :tl] = src
                yb[bi, :tl] = r["y"]

            optimizer.zero_grad()
            logits = model(torch.from_numpy(xb), torch.tensor(lens, dtype=torch.long))
            loss = criterion(logits.reshape(-1, len(SHOT_CLASSES)), torch.from_numpy(yb).reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_probs = _mask_probs_serve(_predict_rallies_probs(val_rallies, "X_exact"), val_mask)
        val_pred = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(y_val_flat, val_pred))
        val_mf1 = float(f1_score(y_val_flat, val_pred, average="macro", zero_division=0))
        history.append({"epoch": ep, "loss": round(ep_loss / max(1, n_batches), 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_mf1, 4)})
        if val_mf1 > best_val_f1:
            best_val_f1 = val_mf1
            best_epoch = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, 40, epochs):
            print(f"  [ShotSeqNet ep {ep:02d}/{epochs}] loss={ep_loss/max(1,n_batches):.4f} val_acc={val_acc:.4f} val_macro_f1={val_mf1:.4f}", flush=True)

    train_sec = round(time.perf_counter() - t0, 2)
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_macro_f1": round(best_val_f1, 4), "train_sec": train_sec, "history_tail": history[-5:], "predict_fn": _predict_rallies_probs}


def train_and_evaluate(
    dataset_dir: pathlib.Path,
    out_model: pathlib.Path,
    out_seq_model: pathlib.Path,
    out_metrics: pathlib.Path,
    seed: int = 42,
    epochs: int = 45,
) -> Dict[str, Any]:
    rallies, match_ids = load_shuttleset_rallies(dataset_dir)
    rng = np.random.default_rng(seed)
    shuffled = list(match_ids)
    rng.shuffle(shuffled)

    n_matches = len(shuffled)
    n_test = max(1, round(n_matches * 0.16))
    n_val = max(1, round(n_matches * 0.16))
    test_matches = set(shuffled[:n_test])
    val_matches = set(shuffled[n_test : n_test + n_val])
    train_matches = set(shuffled[n_test + n_val :])

    train_rallies = [r for r in rallies if r["match_id"] in train_matches]
    val_rallies = [r for r in rallies if r["match_id"] in val_matches]
    test_rallies = [r for r in rallies if r["match_id"] in test_matches]

    X_train, y_train, _, _ = _flatten_rallies(train_rallies, "X_exact")
    X_val, y_val, val_mask, _ = _flatten_rallies(val_rallies, "X_exact")
    X_test, y_test, test_mask, test_raw = _flatten_rallies(test_rallies, "X_exact")

    print(
        f"Loaded {len(rallies)} real BWF rallies ({len(y_train)} train / {len(y_val)} val / {len(y_test)} test strokes) "
        f"across {n_matches} matches ({len(train_matches)}/{len(val_matches)}/{len(test_matches)}).",
        flush=True,
    )

    # 1. Train HGB v2 (compare unweighted vs sqrt-balanced on val_matches)
    hgb_configs = {
        "unweighted": None,
        "sqrt_balanced": np.sqrt(compute_sample_weight("balanced", y_train)),
    }
    best_hgb_key = "unweighted"
    best_hgb_val_f1 = -1.0
    hgb_val_scores: Dict[str, Dict[str, float]] = {}
    hgb_models: Dict[str, HistGradientBoostingClassifier] = {}
    for key, sw in hgb_configs.items():
        clf = HistGradientBoostingClassifier(
            learning_rate=0.055,
            max_iter=420,
            max_leaf_nodes=50,
            min_samples_leaf=20,
            l2_regularization=1.2,
            random_state=seed,
        )
        clf.fit(X_train, y_train, sample_weight=sw)
        pv = _mask_probs_serve(clf.predict_proba(X_val), val_mask)
        pv_pred = np.argmax(pv, axis=1)
        acc = float(accuracy_score(y_val, pv_pred))
        mf1 = float(f1_score(y_val, pv_pred, average="macro", zero_division=0))
        hgb_val_scores[key] = {"val_accuracy": round(acc, 4), "val_macro_f1": round(mf1, 4)}
        hgb_models[key] = clf
        print(f"[VAL] HGB_v2 ({key}): accuracy={acc:.4f}, macro_f1={mf1:.4f}", flush=True)
        if mf1 > best_hgb_val_f1:
            best_hgb_val_f1 = mf1
            best_hgb_key = key

    hgb_val_probs = _mask_probs_serve(hgb_models[best_hgb_key].predict_proba(X_val), val_mask)

    # 2. Train PyTorch ShotSeqNet (BiGRU across full rally sequences)
    print(f"\nTraining PyTorch ShotSeqNet BiGRU ({epochs} epochs, {len(FEATURE_NAMES)}D features, 7 classes)...", flush=True)
    seq_model, seq_info = _train_shot_seq_net(train_rallies, val_rallies, seed=seed, epochs=epochs)
    seq_predict_fn = seq_info.pop("predict_fn")
    seq_val_probs = _mask_probs_serve(seq_predict_fn(val_rallies, "X_exact"), val_mask)

    # 3. Tune soft-ensemble weight alpha on validation matches
    best_alpha = 0.65
    best_ens_val_f1 = -1.0
    alpha_sweep: Dict[str, float] = {}
    for alpha in (0.0, 0.25, 0.4, 0.5, 0.6, 0.65, 0.75, 0.85, 1.0):
        ens_p = _mask_probs_serve(alpha * seq_val_probs + (1.0 - alpha) * hgb_val_probs, val_mask)
        f1 = float(f1_score(y_val, np.argmax(ens_p, axis=1), average="macro", zero_division=0))
        alpha_sweep[f"{alpha:.2f}"] = round(f1, 4)
        if f1 > best_ens_val_f1:
            best_ens_val_f1 = f1
            best_alpha = alpha
    print(f"[VAL] Best ensemble weight alpha={best_alpha:.2f} (val_macro_f1={best_ens_val_f1:.4f}) sweep={alpha_sweep}", flush=True)

    # Refit HGB v2 on train+val for final held-out test reporting (keep ShotSeqNet selected by val early stop)
    X_tv = np.vstack([X_train, X_val])
    y_tv = np.concatenate([y_train, y_val])
    sw_tv = np.sqrt(compute_sample_weight("balanced", y_tv)) if best_hgb_key == "sqrt_balanced" else None
    final_hgb = HistGradientBoostingClassifier(
        learning_rate=0.055,
        max_iter=420,
        max_leaf_nodes=50,
        min_samples_leaf=20,
        l2_regularization=1.2,
        random_state=seed,
    )
    final_hgb.fit(X_tv, y_tv, sample_weight=sw_tv)

    # Held-out BWF test predictions
    hgb_test_probs = _mask_probs_serve(final_hgb.predict_proba(X_test), test_mask)
    seq_test_probs = _mask_probs_serve(seq_predict_fn(test_rallies, "X_exact"), test_mask)
    ens_test_probs = _mask_probs_serve(best_alpha * seq_test_probs + (1.0 - best_alpha) * hgb_test_probs, test_mask)

    hgb_test_pred = np.argmax(hgb_test_probs, axis=1)
    seq_test_pred = np.argmax(seq_test_probs, axis=1)
    ens_test_pred = np.argmax(ens_test_probs, axis=1)

    # Tier 1 rule baseline on exact same test strokes
    class_to_idx = {c: i for i, c in enumerate(SHOT_CLASSES)}
    rule_preds: List[int] = []
    for rr in test_raw:
        p_lbl = _classify_shot_type(
            rr["is_first"],
            rr["avg_kmh"],
            rr["from_m"],
            rr["to_m"],
            early_dy_norm=0.0,
            v_after_30=0.0,
            peak_rise_px=0.0,
            flight_sec=rr["flight_sec"],
            is_overhead=rr["is_overhead"],
            frame_h=720.0,
        )
        rule_preds.append(class_to_idx.get(p_lbl or "Drive", class_to_idx["Drive"]))
    rule_preds_arr = np.array(rule_preds, dtype=np.int64)

    def _summarize(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
        return {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
            "non_serve_6class": _non_serve_metrics(yt, yp),
        }

    report = classification_report(y_test, ens_test_pred, target_names=list(SHOT_CLASSES), output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, ens_test_pred).tolist()

    # Save PyTorch ShotSeqNet weights + updated HGB v2 joblib
    import torch

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_seq_model.parent.mkdir(parents=True, exist_ok=True)
    trained_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    ens_sum = _summarize(y_test, ens_test_pred)
    hgb_sum = _summarize(y_test, hgb_test_pred)
    seq_sum = _summarize(y_test, seq_test_pred)
    rule_sum = _summarize(y_test, rule_preds_arr)

    joblib.dump(
        {
            "model": final_hgb,
            "model_name": f"HistGradientBoosting_v2_{best_hgb_key}",
            "classes": list(SHOT_CLASSES),
            "feature_names": list(FEATURE_NAMES),
            "dataset": "ShuttleSet (wywyWang/CoachAI-Projects, MIT)",
            "trained_at": trained_at,
            "test_accuracy": hgb_sum["accuracy"],
            "test_macro_f1": hgb_sum["macro_f1"],
        },
        str(out_model),
        compress=3,
    )

    torch.save(
        {
            "state_dict": seq_model.state_dict(),
            "model_name": "ShotSeqNet_BiGRU_v1",
            "classes": list(SHOT_CLASSES),
            "feature_names": list(FEATURE_NAMES),
            "in_dim": len(FEATURE_NAMES),
            "hidden_dim": 96,
            "ensemble_seq_weight": best_alpha,
            "dataset": "ShuttleSet (wywyWang/CoachAI-Projects, MIT)",
            "trained_at": trained_at,
            "test_accuracy": seq_sum["accuracy"],
            "test_macro_f1": seq_sum["macro_f1"],
        },
        str(out_seq_model),
    )

    metrics = {
        "run_id": "training_run_1a_shot_seq_net",
        "dataset": "ShuttleSet (human-annotated BWF singles matches, MIT license)",
        "evaluation_scope": "Rally-sequence court-meter kinematics with hitter + opponent positions (held-out match split, NOT raw video TrackNetV3 end-to-end)",
        "seed": seed,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "classes": list(SHOT_CLASSES),
        "split": {
            "total_matches": n_matches,
            "train_matches": len(train_matches),
            "val_matches": len(val_matches),
            "test_matches": len(test_matches),
            "train_rallies": len(train_rallies),
            "val_rallies": len(val_rallies),
            "test_rallies": len(test_rallies),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
        },
        "label_mapping": SHUTTLESET_TO_SMASHLOG,
        "run0_reference_6class": {
            "model": "HistGradientBoosting_v1 (18D shuttle-only, no Serve)",
            "accuracy": 0.8734,
            "macro_f1": 0.8513,
            "drive_f1": 0.602,
        },
        "validation": {
            "hgb_v2_candidates": hgb_val_scores,
            "selected_hgb_weighting": best_hgb_key,
            "shot_seq_net": seq_info,
            "ensemble_alpha_sweep": alpha_sweep,
            "selected_ensemble_seq_weight": best_alpha,
        },
        "model_sizes_bytes": {
            "shot_classifier_v1_joblib": out_model.stat().st_size,
            "shot_seq_net_v1_pt": out_seq_model.stat().st_size,
        },
        "rule_baseline_on_test": rule_sum,
        "hgb_v2_on_test": hgb_sum,
        "shot_seq_net_on_test": seq_sum,
        "ml_tier2_on_test": {
            **ens_sum,
            "per_class": {
                cls: {
                    "precision": round(float(report[cls]["precision"]), 4),
                    "recall": round(float(report[cls]["recall"]), 4),
                    "f1": round(float(report[cls]["f1-score"]), 4),
                    "support": int(report[cls]["support"]),
                }
                for cls in SHOT_CLASSES
            },
            "confusion_matrix_labels": list(SHOT_CLASSES),
            "confusion_matrix": cm,
        },
        "test_match_ids": sorted(test_matches),
    }
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nSaved HGB v2: {out_model} ({out_model.stat().st_size / 1024:.1f} KB)")
    print(f"Saved ShotSeqNet BiGRU: {out_seq_model} ({out_seq_model.stat().st_size / 1024:.1f} KB)")
    print(f"\nHeld-out BWF test ({len(y_test)} strokes, {len(test_matches)} matches):")
    print(f"  Tier 1 rules:      7-cls acc={rule_sum['accuracy']:.4f} F1={rule_sum['macro_f1']:.4f} | 6-cls acc={rule_sum['non_serve_6class']['accuracy']:.4f} F1={rule_sum['non_serve_6class']['macro_f1']:.4f}")
    print(f"  HGB v2 (26D):      7-cls acc={hgb_sum['accuracy']:.4f} F1={hgb_sum['macro_f1']:.4f} | 6-cls acc={hgb_sum['non_serve_6class']['accuracy']:.4f} F1={hgb_sum['non_serve_6class']['macro_f1']:.4f}")
    print(f"  ShotSeqNet BiGRU:  7-cls acc={seq_sum['accuracy']:.4f} F1={seq_sum['macro_f1']:.4f} | 6-cls acc={seq_sum['non_serve_6class']['accuracy']:.4f} F1={seq_sum['non_serve_6class']['macro_f1']:.4f}")
    print(f"  Ensemble (w={best_alpha:.2f}): 7-cls acc={ens_sum['accuracy']:.4f} F1={ens_sum['macro_f1']:.4f} | 6-cls acc={ens_sum['non_serve_6class']['accuracy']:.4f} F1={ens_sum['non_serve_6class']['macro_f1']:.4f}")
    for cls in SHOT_CLASSES:
        p = report[cls]
        print(f"    {cls:6s}: P={p['precision']:.3f} R={p['recall']:.3f} F1={p['f1-score']:.3f} (n={int(p['support'])})")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Run #1A: 7-class ShotSeqNet BiGRU + HGB v2 on ShuttleSet.")
    parser.add_argument("--dataset-dir", default="data/shuttleset")
    parser.add_argument("--out-model", default="weights/shot_classifier_v1.joblib")
    parser.add_argument("--out-seq-model", default="weights/shot_seq_net_v1.pt")
    parser.add_argument("--out-metrics", default="eval/shot_classifier_metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    train_and_evaluate(
        pathlib.Path(args.dataset_dir),
        pathlib.Path(args.out_model),
        pathlib.Path(args.out_seq_model),
        pathlib.Path(args.out_metrics),
        seed=args.seed,
        epochs=args.epochs,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
