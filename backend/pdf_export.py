from __future__ import annotations
import html as html_lib
import os
import pathlib
import socket
import subprocess
import tempfile
import time
import urllib.request
from typing import Any, Dict, Optional
from backend.analytics import compute_session_analytics


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ok(url: str, timeout_sec: float = 8.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _render_fallback_html(session: Dict[str, Any], match_doc: Dict[str, Any]) -> str:
    """Clean Vietnamese A4 HTML report used only if React dist bundle has not been built yet."""
    analytics = compute_session_analytics(match_doc, edits=session.get("edits"))
    title = html_lib.escape(str(session.get("title") or "Báo cáo phân tích cầu lông"))
    played_at = html_lib.escape(str(session.get("played_at") or "")[:10])
    smash_spd = f"{analytics['max_smash_kmh']} km/h" if analytics["max_smash_kmh"] is not None else "Chưa đo được"
    longest = analytics["longest_rally"]
    longest_txt = f"{longest['shot_count']} cú ({longest['duration_sec']}s)" if longest else "Chưa đo được"

    player_rows = "".join(
        f"""
        <tr>
          <td>{html_lib.escape(str(p['name']))}</td>
          <td>Đội {html_lib.escape(str(p['team']))}</td>
          <td>{p['total_distance_m']} m</td>
          <td>{p['max_speed_mps']} m/s</td>
          <td>{p['shot_count']}</td>
          <td>{p['smash_count']}</td>
          <td>{f"{p['attack_pct']}%" if p['attack_pct'] is not None else "Chưa đo được"}</td>
        </tr>
        """
        for p in analytics["players"]
    )

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<style>
  @page {{ size: A4; margin: 12mm; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; color: #0f172a; background: #ffffff; margin: 0; }}
  .hero {{ background: #f7fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; margin-bottom: 16px; }}
  .badge {{ display: inline-block; background: #fef2f2; color: #b91c1c; padding: 3px 8px; border-radius: 6px; font-size: 12px; font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }}
  .kpi {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: #0f172a; }}
  .kpi-lbl {{ font-size: 11px; color: #475569; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px; text-align: left; }}
  th {{ background: #f8fafc; color: #334155; }}
</style>
</head>
<body data-report-ready="true">
  <div class="hero">
    <span class="badge">CourtVision — Báo cáo phân tích cầu lông</span>
    <h1>{title}</h1>
    <p>Ngày: {played_at} · Chế độ: {html_lib.escape(str(analytics['mode']))} · Tổng chạm cầu: {analytics['shots_count']} chạm ({analytics['rallies_count']} pha cầu)</p>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">Tổng chạm cầu</div><div class="kpi-val">{analytics['shots_count']}</div></div>
    <div class="kpi"><div class="kpi-lbl">Smash cao nhất</div><div class="kpi-val">{smash_spd}</div></div>
    <div class="kpi"><div class="kpi-lbl">Tổng quãng đường</div><div class="kpi-val">{analytics['total_distance_m']} m</div></div>
    <div class="kpi"><div class="kpi-lbl">Pha dài nhất</div><div class="kpi-val">{longest_txt}</div></div>
  </div>
  <h2>Số liệu vận động viên</h2>
  <table>
    <thead><tr><th>VĐV</th><th>Đội</th><th>Quãng đường</th><th>Tốc độ max</th><th>Cú đánh</th><th>Smash</th><th>Tấn công</th></tr></thead>
    <tbody>{player_rows}</tbody>
  </table>
</body>
</html>"""


def export_session_pdf(
    session: Dict[str, Any],
    match_doc: Dict[str, Any],
    out_pdf_path: pathlib.Path,
    storage_dir: pathlib.Path,
    frontend_url: Optional[str] = None,
) -> pathlib.Path:
    """Render React `/report/:id?print=1` (via Playwright Chromium) to an A4 PDF file."""
    root = pathlib.Path(__file__).resolve().parent.parent
    render_script = root / "frontend" / "scripts" / "render_pdf.mjs"
    dist_index = root / "frontend" / "dist" / "index.html"
    sid = session["session_id"]

    if frontend_url:
        target_url = f"{frontend_url.rstrip('/')}/?report=1&session={sid}&print=1"
        res = subprocess.run(
            ["node", str(render_script), "--url", target_url, "--out", str(out_pdf_path)],
            cwd=str(root / "frontend"),
            capture_output=True,
            text=True,
            timeout=45,
        )
        if res.returncode != 0 or not out_pdf_path.exists():
            raise RuntimeError(f"Lỗi xuất PDF: {(res.stderr or res.stdout)[-400:]}")
        return out_pdf_path

    if dist_index.exists():
        port = _pick_free_port()
        env = dict(os.environ)
        env["PORT"] = str(port)
        env["STORAGE_DIR"] = str(storage_dir)
        srv = subprocess.Popen(
            ["node", "server.mjs"],
            cwd=str(root / "frontend"),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            if not _wait_http_ok(f"{base}/api/sessions/{sid}"):
                raise RuntimeError("Frontend server tạm thời không khởi động được để xuất PDF")
            res = subprocess.run(
                ["node", str(render_script), "--url", f"{base}/?report=1&session={sid}&print=1", "--out", str(out_pdf_path)],
                cwd=str(root / "frontend"),
                capture_output=True,
                text=True,
                timeout=45,
            )
            if res.returncode != 0 or not out_pdf_path.exists():
                raise RuntimeError(f"Lỗi xuất PDF: {(res.stderr or res.stdout)[-400:]}")
            return out_pdf_path
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=4)
            except Exception:
                srv.kill()

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(_render_fallback_html(session, match_doc))
        html_path = pathlib.Path(tf.name)
    try:
        res = subprocess.run(
            ["node", str(render_script), "--html", str(html_path), "--out", str(out_pdf_path)],
            cwd=str(root / "frontend"),
            capture_output=True,
            text=True,
            timeout=45,
        )
        if res.returncode != 0 or not out_pdf_path.exists():
            raise RuntimeError(f"Lỗi xuất PDF: {(res.stderr or res.stdout)[-400:]}")
        return out_pdf_path
    finally:
        html_path.unlink(missing_ok=True)
