import duckdb
from omegaconf import DictConfig
from pathlib import Path
from src.data.loader import get_cutoff

HOUR = 3600000000

def build_requests(connection, split, cutoff, anchor_window, targets_dir):
    if split == 'test':
        requests = connection.sql(f"""
            SELECT
                r.request_idx,
                r.request_id,
                r.anchor_view_offset_us,
                u.user_idx,
                f.microcat_id,
                f.region_id,
                f.location_id,
                i.item_idx AS anchor_item_idx,
                f.features_idx AS anchor_features_idx,
                {cutoff}::BIGINT AS cutoff_us
            FROM (
                SELECT
                    *,
                    ROW_NUMBER() OVER () AS request_idx
                FROM raw_requests
            ) AS r
            JOIN user_map AS u USING (user_id)
            JOIN item_map AS i ON i.item_id = r.anchor_item_id
            JOIN items_features AS f ON f.item_idx = i.item_idx
            ORDER BY r.request_idx
        """)
    else:
        requests = connection.sql(f"""
            WITH anchors AS (
                SELECT
                    e.user_idx,
                    e.item_idx,
                    e.event_time_offset_us,
                    f.item_id,
                    f.features_idx,
                    f.microcat_id,
                    f.region_id,
                    f.location_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY e.user_idx, f.microcat_id, f.region_id
                        ORDER BY e.event_time_offset_us DESC, f.item_id
                    ) AS position
                FROM events AS e
                JOIN items_features AS f USING (item_idx)
                WHERE e.event_type = 'view'
                    AND e.event_time_offset_us >= {cutoff - anchor_window}
                    AND e.event_time_offset_us < {cutoff}
                    AND f.region_id IS NOT NULL
            )
            SELECT
                a.user_idx,
                a.microcat_id,
                a.region_id,
                a.location_id,
                a.item_idx AS anchor_item_idx,
                a.features_idx AS anchor_features_idx,
                a.event_time_offset_us AS anchor_view_offset_us,
                {cutoff}::BIGINT AS cutoff_us,
                ROW_NUMBER() OVER (ORDER BY a.user_idx, a.microcat_id, a.region_id) AS request_idx,
                'h_{split}_' || u.user_id || '_' || a.item_id AS request_id
            FROM anchors AS a
            JOIN user_map AS u USING (user_idx)
            WHERE a.position = 1
            ORDER BY request_idx
        """)

    file = targets_dir / f"{split}_requests.parquet"
    requests.write_parquet(str(file), compression="zstd")


def build_window_targets(connection, start, end, targets_dir, split):
    targets = connection.sql(f"""
        SELECT
            q.request_idx,
            m.item_idx,
            m.first_message_us
        FROM first_messages AS m
        JOIN selected_requests AS q USING (user_idx)
        JOIN items_features AS f ON f.item_idx = m.item_idx
        WHERE m.first_message_us >= {start}
            AND m.first_message_us < {end}
            AND m.item_idx <> q.anchor_item_idx
            AND f.microcat_id = q.microcat_id
            AND f.region_id = q.region_id
        ORDER BY q.request_idx, m.item_idx
    """)
    file = targets_dir / f"{split}_targets.parquet"
    targets.write_parquet(str(file), compression="zstd")


def build_targets(cfg: DictConfig):
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / cfg.dataset.raw_dir
    events_dir = project_root / cfg.output_root / "events"
    features_dir = project_root / cfg.output_root / "features"
    targets_dir = project_root / cfg.output_root / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(":memory:")
    connection.execute("SET enable_progress_bar = true")

    connection.read_parquet(str(features_dir / "users.parquet")).create_view("user_map")
    connection.read_parquet(str(features_dir / "items.parquet")).create_view("item_map")
    connection.read_parquet(str(events_dir / "test_events.parquet")).create_view("full_events")
    connection.read_parquet(str(raw_dir / "requests_extra.parquet")).create_view("raw_requests")

    connection.execute("""
        CREATE TEMP TABLE first_messages AS
        SELECT
            user_idx,
            item_idx,
            min(event_time_offset_us) AS first_message_us
        FROM full_events
        WHERE event_type = 'first_text_message'
        GROUP BY user_idx, item_idx
    """)

    splits = ['train', 'val', 'test']
    for split in splits:
        cutoff = get_cutoff(cfg, split)
        events_file = events_dir / f"{split}_events.parquet"
        features_file = features_dir / f"catalog_{split}.parquet"

        connection.read_parquet(str(events_file)).create_view("events", replace=True)
        connection.read_parquet(str(features_file)).create_view("items_features", replace=True)

        build_requests(connection, split, cutoff, cfg.split.anchor_window_hours * HOUR, targets_dir)
        if split != 'test':
            file = targets_dir / f"{split}_requests.parquet"
            connection.read_parquet(str(file)).create_view("selected_requests", replace=True)
            build_window_targets(connection, cutoff, cutoff + cfg.split.target_window_hours * HOUR, targets_dir, split)

    connection.close()
