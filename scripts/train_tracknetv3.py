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
import numpy as np

from ai_core.shuttle import TRACKNET_H, TRACKNET_W, build_tracknetv3_model

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def generate_gaussian_heatmap(
    cx: float,
    cy: float,
    width: int = TRACKNET_W,
    height: int = TRACKNET_H,
    sigma: float = 2.5,
) -> np.ndarray:
    """Create a 2D Gaussian heatmap peak in [0, 1] for a visible shuttle coordinate at (cx, cy)."""
    hm = np.zeros((height, width), dtype=np.float32)
    radius = max(3, int(math.ceil(sigma * 3.5)))
    x0 = max(0, int(math.floor(cx)) - radius)
    x1 = min(width, int(math.ceil(cx)) + radius + 1)
    y0 = max(0, int(math.floor(cy)) - radius)
    y1 = min(height, int(math.ceil(cy)) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return hm
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    hm[y0:y1, x0:x1] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    return hm


def tracknetv3_focal_wbce_loss(pred: Any, target: Any, eps: float = 1e-6) -> Any:
    """TrackNetV3 weighted focal binary cross-entropy loss emphasizing rare positive shuttle peaks."""
    import torch

    p = torch.clamp(pred, min=eps, max=1.0 - eps)
    pos_term = ((1.0 - p) ** 2) * target * torch.log(p)
    neg_term = (p ** 2) * (1.0 - target) * torch.log(1.0 - p)
    return -torch.mean(pos_term + neg_term)


def load_shuttle_annotations(label_path: pathlib.Path) -> Dict[int, Tuple[bool, Optional[float], Optional[float]]]:
    """Load TrackNet CSV (Frame, Visibility, X, Y) or SmashLog JSON (gt_shuttle_px) annotations."""
    anns: Dict[int, Tuple[bool, Optional[float], Optional[float]]] = {}
    if label_path.suffix.lower() == ".json":
        doc = json.loads(label_path.read_text(encoding="utf-8"))
        for row in doc.get("gt_shuttle_px", []):
            f_i = int(row["frame"])
            vis = bool(row.get("visible")) and row.get("x_px") is not None and row.get("y_px") is not None
            anns[f_i] = (vis, float(row["x_px"]) if vis else None, float(row["y_px"]) if vis else None)
    else:
        with label_path.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                norm = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
                f_i = int(norm["frame"])
                vis = int(float(norm.get("visibility", "0") or 0)) == 1
                x_raw = norm.get("x", "")
                y_raw = norm.get("y", "")
                if vis and x_raw != "" and y_raw != "":
                    anns[f_i] = (True, float(x_raw), float(y_raw))
                else:
                    anns[f_i] = (False, None, None)
    return anns


def _compute_median_bg(video_path: pathlib.Path, n_samples: int = 36) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    positions = list(dict.fromkeys(int(x) for x in np.linspace(0, total - 1, num=min(n_samples, total))))
    samples: List[np.ndarray] = []
    for p in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, fr = cap.read()
        if ok and fr is not None:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            samples.append(cv2.resize(rgb, (TRACKNET_W, TRACKNET_H), interpolation=cv2.INTER_AREA))
    cap.release()
    if not samples:
        raise ValueError(f"Video has 0 readable frames: {video_path}")
    return (np.median(np.stack(samples, axis=0), axis=0).astype(np.float32) / 255.0).transpose(2, 0, 1)


def _freeze_encoder(model: Any) -> int:
    frozen = 0
    for name in ("down_block_1", "down_block_2", "down_block_3", "bottleneck"):
        block = getattr(model, name, None)
        if block is None:
            continue
        for p in block.parameters():
            p.requires_grad = False
            frozen += p.numel()
    return frozen


def _build_windows_from_manifest(
    manifest: List[Dict[str, str]],
    seq_len: int = 8,
    stride: int = 4,
) -> List[Dict[str, Any]]:
    """Index sliding 8-frame training windows across annotated video/label pairs."""
    clips: List[Dict[str, Any]] = []
    for entry in manifest:
        vpath = pathlib.Path(entry["video"])
        lpath = pathlib.Path(entry["labels"])
        if not vpath.exists() or not lpath.exists():
            raise FileNotFoundError(f"Missing video or labels in manifest: {entry}")
        cap = cv2.VideoCapture(str(vpath))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if vw <= 0 or vh <= 0 or total < seq_len:
            continue
        anns = load_shuttle_annotations(lpath)
        bg_chw = _compute_median_bg(vpath)
        starts = list(range(0, total - seq_len + 1, stride))
        clips.append({"video": vpath, "vw": vw, "vh": vh, "anns": anns, "bg_chw": bg_chw, "starts": starts})
    return clips


def _load_window_tensor(clip: Dict[str, Any], start: int, seq_len: int = 8, sigma: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(clip["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    chw_list = [clip["bg_chw"]]
    targets = np.zeros((seq_len, TRACKNET_H, TRACKNET_W), dtype=np.float32)
    vw, vh = float(clip["vw"]), float(clip["vh"])
    anns = clip["anns"]

    for t in range(seq_len):
        ok, fr = cap.read()
        if not ok or fr is None:
            chw_list.append(np.zeros((3, TRACKNET_H, TRACKNET_W), dtype=np.float32))
            continue
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (TRACKNET_W, TRACKNET_H), interpolation=cv2.INTER_AREA)
        chw_list.append((resized.astype(np.float32) / 255.0).transpose(2, 0, 1))
        vis, x_px, y_px = anns.get(start + t, (False, None, None))
        if vis and x_px is not None and y_px is not None:
            targets[t] = generate_gaussian_heatmap(
                x_px * TRACKNET_W / max(1.0, vw),
                y_px * TRACKNET_H / max(1.0, vh),
                sigma=sigma,
            )
    cap.release()
    return np.concatenate(chw_list, axis=0), targets


def fine_tune_tracknetv3(
    manifest_path: pathlib.Path,
    out_weights: pathlib.Path,
    init_weights: Optional[pathlib.Path] = None,
    epochs: int = 12,
    batch_size: int = 4,
    lr: float = 1e-4,
    stride: int = 4,
    freeze_encoder: bool = True,
    sigma: float = 2.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fine-tune TrackNetV3 (27ch 8-frame + median bg) on human-annotated shuttle video clips."""
    import torch

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_clips = _build_windows_from_manifest(manifest.get("train", []), stride=stride)
    val_clips = _build_windows_from_manifest(manifest.get("val", []), stride=8)
    if not train_clips:
        raise ValueError(f"No valid training clips found in manifest: {manifest_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = build_tracknetv3_model(in_dim=27, out_dim=8).to(device)
    if init_weights is not None:
        if not init_weights.exists():
            raise FileNotFoundError(f"Missing init TrackNetV3 weights: {init_weights}")
        ckpt = torch.load(str(init_weights), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)

    frozen_params = _freeze_encoder(model) if freeze_encoder else 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    train_index = [(ci, s) for ci, c in enumerate(train_clips) for s in c["starts"]]
    val_index = [(ci, s) for ci, c in enumerate(val_clips) for s in c["starts"]]

    best_val_loss = float("inf")
    best_sd: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_index))
        ep_loss = 0.0
        n_b = 0
        for b_start in range(0, len(order), batch_size):
            batch_items = [train_index[int(i)] for i in order[b_start : b_start + batch_size]]
            xs, ys = [], []
            for ci, st in batch_items:
                x_np, y_np = _load_window_tensor(train_clips[ci], st, sigma=sigma)
                xs.append(x_np)
                ys.append(y_np)
            xb = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            yb = torch.from_numpy(np.stack(ys, axis=0)).to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = tracknetv3_focal_wbce_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        avg_tr = ep_loss / max(1, n_b)
        avg_va = avg_tr
        if val_index:
            model.eval()
            va_sum = 0.0
            va_n = 0
            with torch.inference_mode():
                for b_start in range(0, len(val_index), batch_size):
                    batch_items = val_index[b_start : b_start + batch_size]
                    xs, ys = [], []
                    for ci, st in batch_items:
                        x_np, y_np = _load_window_tensor(val_clips[ci], st, sigma=sigma)
                        xs.append(x_np)
                        ys.append(y_np)
                    xb = torch.from_numpy(np.stack(xs, axis=0)).to(device)
                    yb = torch.from_numpy(np.stack(ys, axis=0)).to(device)
                    va_sum += float(tracknetv3_focal_wbce_loss(model(xb), yb).item())
                    va_n += 1
            avg_va = va_sum / max(1, va_n)

        history.append({"epoch": ep, "train_loss": round(avg_tr, 6), "val_loss": round(avg_va, 6)})
        print(f"[TrackNetV3 ep {ep:02d}/{epochs}] device={device} train_loss={avg_tr:.6f} val_loss={avg_va:.6f}", flush=True)
        if avg_va <= best_val_loss:
            best_val_loss = avg_va
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_sd,
            "trained_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "best_val_loss": round(best_val_loss, 6),
            "freeze_encoder": freeze_encoder,
            "frozen_params": frozen_params,
        },
        str(out_weights),
    )
    return {
        "device": device,
        "train_windows": len(train_index),
        "val_windows": len(val_index),
        "frozen_params": frozen_params,
        "best_val_loss": round(best_val_loss, 6),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "out_weights": str(out_weights),
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune TrackNetV3 on real annotated badminton shuttle videos (recommended: GPU).")
    parser.add_argument("--manifest", required=True, help="JSON manifest: {'train': [{'video': ..., 'labels': ...}], 'val': [...]}")
    parser.add_argument("--init-weights", default="weights/tracknetv3.pt")
    parser.add_argument("--out-weights", required=True, help="Output checkpoint path (do not overwrite base weights blindly)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--no-freeze-encoder", action="store_true")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = fine_tune_tracknetv3(
        pathlib.Path(args.manifest),
        pathlib.Path(args.out_weights),
        init_weights=pathlib.Path(args.init_weights) if args.init_weights else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        stride=args.stride,
        freeze_encoder=not args.no_freeze_encoder,
        sigma=args.sigma,
        seed=args.seed,
    )
    print(f"Saved TrackNetV3 checkpoint: {res['out_weights']} (best_val_loss={res['best_val_loss']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
