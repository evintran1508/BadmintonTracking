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

async function parseJsonSafe(res: Response) {
  const txt = await res.text();
  try {
    return JSON.parse(txt);
  } catch {
    throw new Error(`Lỗi máy chủ (${res.status}): ${txt.slice(0, 120)}`);
  }
}

export async function fetchActiveMatch(sessionId?: string | null): Promise<MatchDocWithEmpty> {
  const qs = sessionId ? `?session=${encodeURIComponent(sessionId)}` : "";
  const res = await fetch(`/api/match${qs}`);
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

export async function deleteActiveMatch(): Promise<void> {
  const res = await fetch("/api/match", { method: "DELETE" });
  if (!res.ok) throw new Error("Không xóa được dữ liệu trận hiện tại");
}

export async function autoSetupVideo(payload: {
  mode: "singles" | "doubles";
  useUploadedVideo: boolean;
  currentFrame?: number;
}) {
  const res = await fetch("/api/auto-setup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok || !data.ok) throw new Error(data.error || "Không tự động dò được sân & VĐV");
  return data;
}

export async function startAiProcess(payload: Record<string, any>) {
  const res = await fetch("/api/process", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không khởi chạy được tiến trình phân tích");
  return data;
}

export async function cancelAiProcess() {
  const res = await fetch("/api/cancel-process", { method: "POST" });
  return parseJsonSafe(res);
}

export async function pollAiProcessStatus() {
  const res = await fetch("/api/process-status");
  return parseJsonSafe(res);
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
    headers: { "Content-Type": "application/json" },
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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(edits),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không cập nhật được chỉnh sửa");
  return data;
}

export async function deleteSessionById(sessionId: string): Promise<void> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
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
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/report/pdf`, { method: "POST" });
  const data = await parseJsonSafe(res);
  if (!res.ok) throw new Error(data.error || "Không tạo được báo cáo PDF");
  return data;
}
