CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    location TEXT NOT NULL,
    source_uri TEXT,
    status TEXT NOT NULL DEFAULT 'STOPPED',
    manual_polygon_json JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO cameras (camera_id, name, location, source_uri, status, manual_polygon_json)
VALUES
    (
        'cam_platform_1',
        'Platform 1 — Track & Fall Monitor',
        'Mainline Platform 1',
        'datasets/railrakshak/data/samples/test.mp4',
        'STOPPED',
        NULL
    ),
    (
        'cam_concourse_1',
        'Concourse 1 — Abandoned Luggage Monitor',
        'North Ticket Concourse',
        'ABODA-master/video1.avi',
        'STOPPED',
        NULL
    )
ON CONFLICT (camera_id) DO NOTHING;

CREATE TABLE IF NOT EXISTS safety_events (
    event_id UUID NOT NULL,
    event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    camera_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN ('TRACK_INTRUSION', 'TRACK_FALL', 'PLATFORM_FALL', 'ABANDONED_LUGGAGE')
    ),
    tier TEXT NOT NULL CHECK (tier IN ('TIER_1_CRITICAL', 'TIER_2_WARNING')),
    trigger_interlock BOOLEAN NOT NULL DEFAULT FALSE,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    track_id INTEGER,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    snapshot_path TEXT,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (
        status IN ('OPEN', 'ACKNOWLEDGED', 'FALSE_ALARM', 'RESOLVED')
    ),
    acknowledged_by TEXT,
    acknowledged_at TIMESTAMPTZ,
    PRIMARY KEY (event_id, event_time)
);

SELECT create_hypertable('safety_events', 'event_time', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_safety_events_event_id ON safety_events (event_id);
CREATE INDEX IF NOT EXISTS idx_safety_events_camera_time ON safety_events (camera_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_safety_events_status ON safety_events (status, event_time DESC);

CREATE TABLE IF NOT EXISTS interlock_logs (
    id SERIAL PRIMARY KEY,
    camera_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('ENGAGED', 'RESET')),
    reason TEXT,
    triggered_by TEXT,
    latency_ms DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS telemetry_metrics (
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    camera_id TEXT NOT NULL,
    fps DOUBLE PRECISION,
    path_a_ms DOUBLE PRECISION,
    pose_ms DOUBLE PRECISION,
    stgcn_ms DOUBLE PRECISION,
    luggage_ms DOUBLE PRECISION,
    vram_mb DOUBLE PRECISION,
    active_persons INTEGER,
    active_bags INTEGER
);

SELECT create_hypertable('telemetry_metrics', 'recorded_at', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_telemetry_camera_time ON telemetry_metrics (camera_id, recorded_at DESC);

CREATE TABLE IF NOT EXISTS shift_summaries (
    id SERIAL PRIMARY KEY,
    shift_start TIMESTAMPTZ NOT NULL,
    shift_end TIMESTAMPTZ NOT NULL,
    summary_markdown TEXT NOT NULL,
    model_used TEXT NOT NULL,
    stats_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
