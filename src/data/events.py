from omegaconf import DictConfig
from pathlib import Path
from tempfile import TemporaryDirectory
from src.data.loader import open_avito_dataset, get_cutoff


def build_events(cfg: DictConfig):
    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / cfg.output_root / "events"
    output_dir.mkdir(parents=True, exist_ok=True)
    features_dir = project_root / cfg.output_root / "features"

    connection = open_avito_dataset(project_root / cfg.dataset.raw_dir)
    connection.execute("SET threads = 2")
    connection.execute("SET memory_limit = '8GB'")
    connection.execute("SET preserve_insertion_order = false")
    connection.read_parquet(str(features_dir / "users.parquet")).create_view("user_map")
    connection.read_parquet(str(features_dir / "items.parquet")).create_view("item_map")

    with TemporaryDirectory(prefix='.events_', dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        cutoff = get_cutoff(cfg, 'test')

        history = connection.sql(f"""
            SELECT
                user_id,
                item_id,
                event_type,
                event_time_offset_us,
                microcat_id AS event_microcat_id,
                location_id AS event_location_id,
                region_id AS event_region_id,
                count(*)::INTEGER AS event_count
            FROM history
            WHERE event_time_offset_us < {cutoff}
            GROUP BY ALL
        """)

        history_file = temporary_dir / 'history.parquet'
        history.write_parquet(str(history_file), compression="zstd")
        connection.read_parquet(str(history_file)).create_view("history_counts")

        for split in ('train', 'val', 'test'):
            cutoff = get_cutoff(cfg, split)
            features_file = features_dir / f"catalog_{split}.parquet"

            connection.read_parquet(str(features_file)).create_view("items_features", replace=True)

            events = connection.sql(f"""
                SELECT
                    u.user_idx,
                    i.item_idx,
                    e.event_type,
                    e.event_time_offset_us,
                    e.event_microcat_id,
                    e.event_location_id,
                    e.event_region_id,
                    e.event_count,
                    COALESCE(f.features_idx, 0)::INTEGER AS features_idx
                FROM history_counts AS e
                JOIN user_map AS u USING (user_id)
                JOIN item_map AS i USING (item_id)
                LEFT JOIN items_features AS f USING (item_idx)
                WHERE e.event_time_offset_us < {cutoff}
            """)

            indexed_file = temporary_dir / f'{split}_indexed.parquet'
            events.write_parquet(str(indexed_file), compression="zstd")
            connection.read_parquet(str(indexed_file)).create_view("indexed_events", replace=True)

            events = connection.sql("""
                SELECT *
                FROM indexed_events
                ORDER BY user_idx, event_time_offset_us, item_idx,
                    event_type, event_microcat_id, event_location_id, event_region_id
            """)

            events_file = output_dir / f"{split}_events.parquet"
            events.write_parquet(str(events_file), compression="zstd")
            indexed_file.unlink()

    connection.close()
