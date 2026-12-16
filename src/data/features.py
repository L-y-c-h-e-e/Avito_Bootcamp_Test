from omegaconf import DictConfig
from pathlib import Path
from src.data.loader import open_avito_dataset, get_cutoff


def build_items_features(connection, split, cutoff):
    if split == 'test':
        metadata = """
            SELECT
                item_id,
                microcat_id,
                location_id,
                region_id
            FROM catalog
        """
    else:
        metadata = f"""
            SELECT
                item_id,
                microcat_id,
                location_id,
                region_id
            FROM history
            WHERE event_time_offset_us < {cutoff}
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY item_id
                ORDER BY
                    event_time_offset_us DESC,
                    microcat_id DESC,
                    location_id DESC,
                    region_id DESC
            ) = 1
        """

    items_features = connection.sql(f"""
        WITH metadata AS ({metadata})
        SELECT
            m.item_id,
            m.microcat_id,
            m.location_id,
            m.region_id,
            i.item_idx,
            ROW_NUMBER() OVER (ORDER BY m.item_id)::INTEGER AS features_idx
        FROM metadata AS m
        JOIN item_map AS i USING (item_id)
        ORDER BY features_idx
    """)

    return items_features


def build_user_map(connection):
    user_map = connection.sql("""
        SELECT
            user_id,
            ROW_NUMBER() OVER (ORDER BY user_id)::INTEGER AS user_idx
        FROM (
            SELECT DISTINCT user_id
            FROM history
        )
        ORDER BY user_idx
    """)
    return user_map


def build_features(cfg: DictConfig):
    project_root = Path(__file__).resolve().parents[2]
    connection = open_avito_dataset(project_root / cfg.dataset.raw_dir)

    output_dir = project_root / cfg.output_root / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    users_map = build_user_map(connection)
    users_map.write_parquet(str(output_dir / "users.parquet"), compression="zstd")

    item_map = connection.sql("""
        SELECT
            item_id,
            ROW_NUMBER() OVER (ORDER BY item_id)::INTEGER AS item_idx
        FROM (
            SELECT item_id FROM history
            UNION
            SELECT item_id FROM catalog
        )
        ORDER BY item_idx
    """)
    map_file = output_dir / "items.parquet"
    item_map.write_parquet(str(map_file), compression="zstd")
    connection.read_parquet(str(map_file)).create_view("item_map")

    for split in ('train', 'val', 'test'):
        cutoff = get_cutoff(cfg, split)
        features_file = output_dir / f"catalog_{split}.parquet"

        items_features = build_items_features(connection, split, cutoff)
        items_features.write_parquet(str(features_file), compression="zstd")

    connection.close()
