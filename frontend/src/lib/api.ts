import type { MatchDocument } from "../types/match";
import type { SessionEdits } from "./matchAnalytics";

export interface MatchDocWithEmpty extends MatchDocument {
  empty?: boolean;
}

export interface SessionItem {
  session_id: string;
  title: string;
  notes: string;
  played_at: string;
  mode: "singles" | "doubles";
  status: string;
  has_video: boolean;
  thumbnail_url?: string;
  summary: Record<string, any>;
  edits: SessionEdits;
  has_pdf: boolean;
  is_mock?: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface CompareResult {
  count: number;
  sessions: Array<{
    session_id: string;
    title: string;
    played_at: string;
    mode: string;
    score?: { teamA: number; teamB: number };
    duration_sec?: number;
    rallies_count: number;
    shots_count: number;
    avg_shots_per_rally: number;
    smash_count: number;
    max_smash_kmh: number | null;
    total_distance_m: number;
    max_player_speed_mps: number;
    attack_pct: number | null;
    deltas: Record<string, number | null>;
  }>;
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  try {
    const token = typeof localStorage !== "undefined" ? localStorage.getItem("smashlog_api_token") : null;
    if (token && token.trim()) {
      headers.Authorization = `Bearer ${token.trim()}`;
    }
  } catch {
    // Ignore storage access errors in restricted browsers
  }
  return headers;
}

async function parseJsonSafe(res: Response) {
  const txt = await res.text();
  try {
    return JSON.parse(txt);
  } catch {
    throw new Error(`Lỗi máy chủ (${res.status}): ${txt.slice(0, 120)}`);
  }
}

export async function fetchActiveMatch(sessionId?: string | null, loadLast = false): Promise<MatchDocWithEmpty> {
  const qs = sessionId ? `?session=${encodeURIComponent(sessionId)}` : loadLast ? "?load=last" : "";
  const res = await fetch(`/api/match${qs}`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

export async function deleteActiveMatch(): Promise<void> {
  const res = await fetch("/api/match", { method: "DELETE", headers: authHeaders() });
  if (!res.ok) throw new Error("Không xóa được dữ liệu trận hiện tại");
}

export async function autoSetupVideo(payload: {
  mode: "singles" | "doubles";
  useUploadedVideo: boolean;
  draft_id?: string;
  video_version?: string;
  currentFrame?: number;
  max_frames?: number;
}) {
  const res = await fetch("/api/auto-setup", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok || !data.ok) throw new Error(data.error || "Không tự động dò được sân & VĐV");
  return data;
}

export async function startAiProcess(payload: Record<string, any>) {
  const res = await fetch("/api/process", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không khởi chạy được tiến trình phân tích");
  return data;
}

export async function cancelAiProcess(jobId?: string) {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : "";
  const res = await fetch(`/api/cancel-process${qs}`, { method: "POST", headers: authHeaders() });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không hủy được phân tích");
  return data;
}

export async function pollAiProcessStatus(jobId?: string) {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : "";
  const res = await fetch(`/api/process-status${qs}`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không đọc được tiến độ phân tích");
  return data;
}

export async function listSessions(params?: { mode?: string; q?: string }): Promise<SessionItem[]> {
  const sp = new URLSearchParams();
  if (params?.mode && params.mode !== "all") sp.set("mode", params.mode);
  if (params?.q) sp.set("q", params.q);
  const qs = sp.toString() ? `?${sp.toString()}` : "";
  const res = await fetch(`/api/sessions${qs}`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không tải được danh sách buổi tập");
  return data.sessions || [];
}

export async function saveSessionMatch(payload: {
  match: MatchDocument;
  title?: string;
  notes?: string;
  session_id?: string;
}): Promise<SessionItem> {
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không lưu được buổi tập");
  return data;
}

export async function fetchSession(sessionId: string): Promise<SessionItem> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không tìm thấy buổi tập");
  return data;
}

export async function fetchSessionMatch(sessionId: string): Promise<MatchDocument> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/match`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không tải được dữ liệu trận");
  return data;
}

export async function updateSessionEdits(sessionId: string, edits: SessionEdits): Promise<SessionItem> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(edits),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không cập nhật được chỉnh sửa");
  return data;
}

export async function deleteSessionById(sessionId: string): Promise<void> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE", headers: authHeaders() });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không xóa được buổi tập");
}

export async function compareSessions(ids: string[]): Promise<CompareResult> {
  const res = await fetch(`/api/sessions/compare?ids=${encodeURIComponent(ids.join(","))}`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không so sánh được các buổi");
  return data;
}

export async function generateSessionPdf(sessionId: string): Promise<{ ok: boolean; pdf_url: string; size_bytes: number }> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/report/pdf`, {
    method: "POST",
    headers: authHeaders(),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không tạo được báo cáo PDF");
  return data;
}

export interface VideoExportStatus {
  ok: boolean;
  status: "IDLE" | "EXPORTING" | "READY" | "FAILED";
  progress: number;
  video_url?: string;
  size_bytes?: number;
  error?: string | null;
}

export async function startSessionVideoExport(
  sessionId: string,
  layers?: Record<string, boolean>
): Promise<VideoExportStatus> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/export/video`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ layers: layers || {} }),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không xuất được video");
  return data;
}

export async function pollSessionVideoExport(sessionId: string): Promise<VideoExportStatus> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/export/video/status`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không kiểm tra được tiến độ xuất video");
  return data;
}

export interface SystemStatus {
  ok: boolean;
  ready: boolean;
  mode: "local" | "remote";
  queue_depth: number;
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  const res = await fetch("/api/system-status");
  return parseJsonSafe(res);
}
