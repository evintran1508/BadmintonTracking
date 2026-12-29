// Auto-generated from schema/match.schema.json — DO NOT EDIT MANUALLY
export interface VideoMeta {
  fps: number;
  total_frames: number;
  duration_sec: number;
  width: number;
  height: number;
  start_frame?: number;
}

export interface CourtDims {
  width: number;
  length: number;
  net_y: number;
}

export interface CalibPoint {
  px: [number, number];
  court_m: [number, number];
}

export interface CourtMeta {
  mode: "singles" | "doubles";
  calibrated?: boolean | null;
  dims_m: CourtDims;
  calib_points: CalibPoint[];
  homography_img_to_court: number[] | null;
  reproj_error_m: number | null;
}

export interface PlayerInfo {
  id: string;
  name: string;
  team: "A" | "B";
  color: string;
}

export interface Rally {
  id: number;
  start_frame: number;
  end_frame: number;
  shot_count: number;
  winner_team?: "A" | "B" | null;
  score_after?: [number, number] | null;
  end_reason?: "winner" | "unforced_error" | "forced_error" | "unknown" | null;
  set_number?: number | null;
}

export interface Shot {
  idx: number;
  rally_id: number;
  frame: number;
  player_id: string;
  shot_type?: "Smash" | "Clear" | "Drop" | "Drive" | "Serve" | "Lift" | "Net" | null;
  speed_kmh: number | null;
  speed_confidence: number;
  from_court_m: [number, number] | null;
  to_court_m: [number, number] | null;
  contact_px?: [number, number] | null;
  landing_px?: [number, number] | null;
  is_attack?: boolean | null;
}

export interface ShuttleFrame {
  x_px: number | null;
  y_px: number | null;
  visible: boolean;
  conf: number;
  interpolated?: boolean | null;
}

export interface PlayerFrame {
  bbox_px: [number, number, number, number] | null;
  foot_px: [number, number] | null;
  foot_court_m: [number, number] | null;
  speed_mps: number | null;
  dist_cum_m: number | null;
  energy: number;
  conf: number;
  kcal_cum?: number | null;
  foot_from_pose?: boolean | null;
  pose_px?: Array<[number, number] | null> | null;
}

export interface FrameRecord {
  i: number;
  t: number;
  shuttle: ShuttleFrame;
  players: Record<string, PlayerFrame>;
  court_visible?: boolean | null;
}

export interface ZonesPct {
  front: number;
  mid: number;
  back: number;
}

export interface PlayerSummary {
  total_distance_m: number | null;
  avg_speed_mps: number | null;
  max_speed_mps: number | null;
  zones_pct: ZonesPct | null;
  kcal_total?: number | null;
}

export interface MatchDocument {
  schema_version: "2.0";
  match_id: string;
  video: VideoMeta;
  court: CourtMeta;
  players: PlayerInfo[];
  rallies: Rally[];
  shots: Shot[];
  frames: FrameRecord[];
  summary: Record<string, PlayerSummary>;
}
