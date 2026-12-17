# TransitGuard AI — UI/UX Design Workspace

This folder is owned by the UI/UX designer for specs, wireframes, exported screenshots, and design token references.

## Figma Workspace
- **Figma File Link:** `[Add Figma URL here]`

## Station Operations Center — Core 4 Screens

1. **Screen 1: Live Station Operations Grid**
   - Multi-camera MJPEG tiles (`cam_platform_1`, `cam_concourse_1`) with real-time 1 Hz FPS / Path A latency HUD.
   - Instant Tier-1 Track Interlock alert banner & audio/visual alarm flash on WebSocket push (`WS /ws/alerts`).
   - Quick "Reset Interlock" action (`POST /api/v1/interlock/{camera_id}/reset`) with operator confirmation.
2. **Screen 2: Triage & Incident Queue**
   - Filterable event feed (`OPEN`, `ACKNOWLEDGED`, `FALSE_ALARM`, `RESOLVED`), severity filter (`TIER_1_CRITICAL`, `TIER_2_WARNING`), and snapshot thumbnail modal (`/snapshots/...`).
3. **Screen 3: Analytics & Shift Handover**
   - Charts from `GET /api/v1/analytics/summary` (hourly TimescaleDB incident buckets, alerts by type/tier, false-alarm ratio, P95 Path A latency vs `< 500 ms` SLA).
   - One-click Shift Safety Report generator (`POST /api/v1/analytics/shift-report`) rendered cleanly as Markdown.
4. **Screen 4: Camera Polygon Calibration**
   - Interactive canvas overlay over a live/paused camera snapshot allowing operators to click/drag polygon vertices and save (`PUT /api/v1/cameras/{camera_id}/polygon`) with instant live hot-reload.

## Design Color Tokens (Dark Operations Theme)

| Role | Token | Hex |
| :--- | :--- | :--- |
| Primary Background | `--bg-canvas` | `#0F172A` |
| Card / Panel Surface | `--bg-surface` | `#1E293B` |
| Subtle Border | `--border-muted` | `#334155` |
| Primary Text | `--text-primary` | `#F8FAFC` |
| Secondary Text | `--text-muted` | `#94A3B8` |
| Safe / Path A SLA Pass | `--status-safe` | `#22C55E` |
| Tier-2 Warning (Fall / Luggage) | `--status-warning` | `#F59E0B` |
| Tier-1 Critical Interlock | `--status-critical` | `#EF4444` |
| Accent Action / Telemetry | `--accent-info` | `#38BDF8` |
