/**
 * Shared TypeScript types matching TransitGuard AI Stage 3 FastAPI & WebSocket schemas.
 */

export type EventType =
  | "TRACK_INTRUSION"
  | "TRACK_FALL"
  | "PLATFORM_FALL"
  | "ABANDONED_LUGGAGE";

export type AlertTier = "TIER_1_CRITICAL" | "TIER_2_WARNING";

export type EventStatus = "OPEN" | "ACKNOWLEDGED" | "FALSE_ALARM" | "RESOLVED";

export interface HealthResponse {
  status: "ok" | "degraded";
  mode: "mock" | "gpu";
  mock_mode: boolean;
  redis: { connected: boolean; error: string | null };
  timescaledb: { connected: boolean; error: string | null };
  gpu: {
    available: boolean;
    name: string;
    vram_used_mb: number;
    vram_total_mb: number;
  };
  active_streams: string[];
  path_b_queue_depth: number;
}

export interface PolygonPayload {
  points: number[][] | number[][][];
  safety_margin_px: number;
  updated_at?: string;
}

export interface InterlockState {
  engaged: boolean;
  camera_id?: string;
  event_id?: string;
  reason?: string;
  latency_ms?: number;
  engaged_at?: string;
}

export interface TelemetryPayload {
  recorded_at?: string;
  camera_id: string;
  mode?: "mock" | "gpu";
  fps: number;
  path_a_ms: number;
  pose_ms: number;
  stgcn_ms: number;
  luggage_ms: number;
  vram_mb: number;
  active_persons: number;
  active_bags: number;
  frames_processed?: number;
}

export interface CameraRecord {
  camera_id: string;
  name: string;
  location: string;
  source_uri: string | null;
  status: "RUNNING" | "STOPPED" | string;
  manual_polygon_json: PolygonPayload | null;
  updated_at: string | null;
  interlock: InterlockState;
  live_metrics: (TelemetryPayload & { running: boolean; last_error: string | null }) | null;
}

export interface CameraStartRequest {
  source_uri?: string | null;
  enable_track_safety?: boolean;
  enable_luggage?: boolean;
  loop?: boolean;
  seg_refresh_sec?: number | null;
}

export interface PolygonCalibrationRequest {
  points: number[][] | number[][][];
  safety_margin_px?: number;
}

export interface SafetyEvent {
  event_id: string;
  event_time: string;
  camera_id: string;
  event_type: EventType;
  tier: AlertTier;
  trigger_interlock: boolean;
  confidence: number;
  track_id: number | null;
  metadata_json: Record<string, unknown>;
  snapshot_path: string | null;
  latency_ms: number;
  status: EventStatus;
  acknowledged_by?: string | null;
  acknowledged_at?: string | null;
}

export interface AcknowledgeEventRequest {
  status: "ACKNOWLEDGED" | "FALSE_ALARM" | "RESOLVED";
  acknowledged_by: string;
}

export interface InterlockResetRequest {
  reason: string;
  triggered_by: string;
}

export interface AnalyticsSummary {
  window_hours: number;
  total_events: number;
  open_events: number;
  acknowledged_events: number;
  false_alarm_events: number;
  resolved_events: number;
  interlock_events: number;
  false_alarm_rate: number;
  by_type: Record<string, number>;
  by_tier: Record<string, number>;
  hourly_incidents: Array<{ bucket: string; count: number }>;
  interlocks_by_action: Record<string, number>;
  mean_path_a_ms: number;
  p95_path_a_ms: number;
  mean_fps: number;
  mean_vram_mb: number;
  telemetry_samples: number;
}

export interface ShiftReport {
  id: number;
  shift_start: string;
  shift_end: string;
  summary_markdown: string;
  model_used: string;
  stats_json: Record<string, unknown>;
  created_at: string;
}

export interface MockTriggerEventRequest {
  camera_id: string;
  event_type: EventType;
  tier: AlertTier;
}

export type WsAlertMessage =
  | SafetyEvent
  | { kind: "telemetry"; payload: TelemetryPayload }
  | {
      kind: "interlock_reset";
      payload: {
        camera_id: string;
        action: "RESET";
        engaged: false;
        reason: string;
        triggered_by: string;
        timestamp: string;
      };
    };
