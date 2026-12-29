export const SHOT_COPY: Record<
  string,
  { label: string; shortLabel: string; upperLabel: string; color: string }
> = {
  Smash: { label: "Đập cầu (Smash)", shortLabel: "Đập cầu", upperLabel: "ĐẬP CẦU (SMASH)", color: "#DC2626" },
  Drop: { label: "Bỏ nhỏ (Drop)", shortLabel: "Bỏ nhỏ", upperLabel: "BỎ NHỎ (DROP)", color: "#8B5CF6" },
  Clear: { label: "Phông cầu (Clear)", shortLabel: "Phông cầu", upperLabel: "PHÔNG CẦU (CLEAR)", color: "#10B981" },
  Net: { label: "Gài lưới (Net)", shortLabel: "Gài lưới", upperLabel: "GÀI LƯỚI (NET)", color: "#0EA5E9" },
  Drive: { label: "Tạt cầu (Drive)", shortLabel: "Tạt cầu", upperLabel: "TẠT CẦU (DRIVE)", color: "#2563EB" },
  Lift: { label: "Lẩy cầu (Lift)", shortLabel: "Lẩy cầu", upperLabel: "LẨY CẦU (LIFT)", color: "#14B8A6" },
  Serve: { label: "Giao cầu (Serve)", shortLabel: "Giao cầu", upperLabel: "GIAO CẦU (SERVE)", color: "#F59E0B" },
};

export function formatTimeClock(totalSeconds: number): string {
  const sec = Math.max(0, Number(totalSeconds) || 0);
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function formatShortClock(totalSeconds: number): string {
  const sec = Math.max(0, Math.round(Number(totalSeconds) || 0));
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}
