import hashlib
import duckdb
import numpy as np
import pyarrow as pa
from pathlib import Path
import pyarrow.parquet as pq
from catboost import FeaturesData
from omegaconf import OmegaConf
from src.ranker.aggregates import prepare_aggregates
from src.ranker.similarity import ALS_COLUMNS, als_directory, prepare_als, add_als_features

ROOT = Path(__file__).resolve().parents[2]


def open_data(cfg, split):
    connection = duckdb.connect(':memory:')
    connection.execute(f'SET threads = {cfg.threads}')
    connection.execute(f"SET memory_limit = '{cfg.memory_limit}'")
    connection.execute('SET preserve_insertion_order = false')
    connection.execute('SET enable_progress_bar = true')
    connection.execute('SET progress_bar_time = 2000')

    directory = ROOT / cfg.processed_dir
    files = {
        'events': directory / 'events' / f'{split}_events.parquet',
        'requests': directory / 'targets' / f'{split}_requests.parquet',
        'items_features': directory / 'features' / f'catalog_{split}.parquet',
        'item_map': directory / 'features' / 'items.parquet',
    }

    if split != 'test':
        files['targets'] = directory / 'targets' / f'{split}_targets.parquet'

    for name, file in files.items():
        connection.read_parquet(str(file)).create_view(name)

    return connection


def open_candidates(connection, run, methods):
    directory = ROOT / run
    connection.read_parquet(str(directory / 'combined' / '*.parquet')).create_view('candidates')

    for name in methods:
        connection.read_parquet(str(directory / name / '*.parquet')).create_view(f'{name}_candidates')


def prepare_batch(connection, methods, start, end):
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE feature_candidates AS
        SELECT *
        FROM candidates
        WHERE request_idx >= {start} AND request_idx < {end}
    """)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE feature_requests AS
        SELECT *
        FROM requests
        WHERE request_idx >= {start} AND request_idx < {end}
    """)

    for name in methods:
        connection.sql(f"""
            SELECT *
            FROM {name}_candidates
            WHERE request_idx >= {start} AND request_idx < {end}
        """).create_view(f'source_{name}', replace=True)


def build_features(connection, cfg):
    label = 'c.label,' if 'label' in connection.table('feature_candidates').columns else ''

    columns = ',\n            '.join(
        f"{name}::{'VARCHAR' if name in cfg.categorical_columns else 'FLOAT'} AS {name}"
        for name in cfg.columns if name not in ALS_COLUMNS
    )
    return connection.sql(f"""
        WITH features AS (
            SELECT
                q.request_idx,
                q.user_idx,
                q.anchor_item_idx,
                c.item_idx,
                {label}
                coalesce(q.microcat_id::VARCHAR, 'unknown') AS microcat_id,

                c.score AS rrf_score,
                c.rank AS rrf_rank,
                coalesce(popularity.rank, {cfg.missing_rank}) AS popularity_rank,
                coalesce(user_history.rank, {cfg.missing_rank}) AS user_history_rank,
                coalesce(user_history.score, {cfg.missing_score}) AS user_history_score,
                coalesce(covisitation.rank, {cfg.missing_rank}) AS covisitation_rank,
                coalesce(history_covisitation.rank, {cfg.missing_rank}) AS history_covisitation_rank,
                coalesce(history_covisitation.score, {cfg.missing_score}) AS history_covisitation_score,
                coalesce(als.rank, {cfg.missing_rank}) AS als_rank,

                coalesce(i.location_id = q.location_id, false)::INTEGER AS same_location,

                coalesce(h.user_item_views, 0) AS user_item_views,
                coalesce(h.user_item_age_hours, {cfg.missing_age_hours}) AS user_item_age_hours,
                coalesce(h.ui_views_24h, 0) AS ui_views_24h,
                coalesce(h.ui_views_72h, 0) AS ui_views_72h,
                coalesce(h.ui_last_view_age, {cfg.missing_age_hours}) AS ui_last_view_age,
                coalesce(h.ui_first_view_age, {cfg.missing_age_hours}) AS ui_first_view_age,
                coalesce(h.ui_interaction_span, 0) AS ui_interaction_span,
                coalesce(h.ui_last_event_type, 'none') AS ui_last_event_type,
                coalesce(h.ui_views_24h::DOUBLE / nullif(g.user_category_views_24h, 0), 0) AS user_seen_candidate_ratio,

                coalesce(u.user_messages_168h, 0) AS user_messages_168h,
                coalesce(g.user_category_messages_168h, 0) AS user_category_messages_168h,

                coalesce(p.item_views_24h, 0) AS item_views_24h,
                coalesce(p.item_views_168h, 0) AS item_views_168h,
                coalesce(p.item_favorites_24h, 0) AS item_favorites_24h,
                coalesce(p.item_favorites_6h, 0) AS item_favorites_6h,
                coalesce(s.item_unique_users_24h, 0) AS item_unique_users_24h,
                coalesce(s.item_first_seen_age, {cfg.missing_age_hours}) AS item_first_seen_age,
                coalesce(s.item_last_seen_age, {cfg.missing_age_hours}) AS item_last_seen_age,

                coalesce(cv.score, 0) AS anchor_covis_count,
                coalesce(cv.score / nullif(sqrt(s.item_covis_users::DOUBLE * a.item_covis_users), 0), 0) AS anchor_covis_cosine,

                (coalesce(p.item_views_6h, 0) + 1.0) * 3
                    / (coalesce(p.item_views_24h, 0) - coalesce(p.item_views_6h, 0) + 3.0) AS item_popularity_trend,
                (coalesce(p.item_messages_24h, 0) + {cfg.rate_prior_views} * coalesce(pr.message_prior_24h, 0))
                    / (coalesce(p.item_views_24h, 0) + {cfg.rate_prior_views}) AS item_message_rate_24h,
                (coalesce(p.item_messages_168h, 0) + {cfg.rate_prior_views} * coalesce(pr.message_prior_168h, 0))
                    / (coalesce(p.item_views_168h, 0) + {cfg.rate_prior_views}) AS item_message_rate_168h,
                (coalesce(p.item_favorites_168h, 0) + {cfg.rate_prior_views} * coalesce(pr.favorite_prior, 0))
                    / (coalesce(p.item_views_168h, 0) + {cfg.rate_prior_views}) AS item_favorite_rate,

                (popularity.item_idx IS NOT NULL)::INTEGER
                    + (user_history.item_idx IS NOT NULL)::INTEGER
                    + (covisitation.item_idx IS NOT NULL)::INTEGER
                    + (history_covisitation.item_idx IS NOT NULL)::INTEGER
                    + (als.item_idx IS NOT NULL)::INTEGER AS n_sources

            FROM feature_candidates AS c
            JOIN feature_requests AS q USING (request_idx)
            LEFT JOIN items_features AS i USING (item_idx)
            LEFT JOIN user_item_stats AS h 
                ON h.user_idx = q.user_idx AND h.item_idx = c.item_idx
            LEFT JOIN user_stats AS u 
                ON u.user_idx = q.user_idx
            LEFT JOIN user_category_stats AS g 
                ON g.user_idx = q.user_idx AND g.microcat_id = q.microcat_id
            LEFT JOIN item_stats AS p 
                ON p.item_idx = c.item_idx
            LEFT JOIN item_priors AS pr 
                ON pr.microcat_id = q.microcat_id
            LEFT JOIN item_extra_stats AS s 
                ON s.item_idx = c.item_idx
            LEFT JOIN item_extra_stats AS a 
                ON a.item_idx = q.anchor_item_idx
            LEFT JOIN anchor_covis_scores AS cv 
                ON cv.source_item_idx = q.anchor_item_idx AND cv.item_idx = c.item_idx
            LEFT JOIN source_popularity AS popularity
                ON popularity.request_idx = c.request_idx AND popularity.item_idx = c.item_idx
            LEFT JOIN source_user_history AS user_history
                ON user_history.request_idx = c.request_idx AND user_history.item_idx = c.item_idx
            LEFT JOIN source_covisitation AS covisitation
                ON covisitation.request_idx = c.request_idx AND covisitation.item_idx = c.item_idx
            LEFT JOIN source_history_covisitation AS history_covisitation
                ON history_covisitation.request_idx = c.request_idx AND history_covisitation.item_idx = c.item_idx
            LEFT JOIN source_als AS als
                ON als.request_idx = c.request_idx AND als.item_idx = c.item_idx
        )
        SELECT
            request_idx,
            item_idx,
            user_idx,
            anchor_item_idx,
            {'label,' if label else ''}
            {columns}
        FROM features
        ORDER BY request_idx, item_idx
    """)


def feature_data(connection, cfg, als):
    data = build_features(connection, cfg).fetchnumpy()
    add_als_features(data, als, cfg.als)

    data.pop('user_idx')
    data.pop('anchor_item_idx')

    return data


def dataset_file(cfg, split, run):
    directory = ROOT / cfg.processed_dir
    files = [
        directory / 'events' / f'{split}_events.parquet',
        directory / 'targets' / f'{split}_requests.parquet',
        directory / 'targets' / f'{split}_targets.parquet',
        directory / 'features' / f'catalog_{split}.parquet'
    ]

    for name in ['combined', *cfg.methods]:
        files.extend(sorted((ROOT / run / name).glob('*.parquet')))
    files.append(ROOT / run / 'config.yaml')

    als_dir = als_directory(run)
    files.extend([als_dir / 'model.npz', als_dir / 'maps.npz', als_dir / 'manifest.json'])

    signature = hashlib.sha256(Path(__file__).read_bytes())
    for name in ['aggregates.py', 'similarity.py']:
        signature.update(Path(__file__).with_name(name).read_bytes())
    signature.update((ROOT / 'src/candidates/covisitation.py').read_bytes())
    signature.update(OmegaConf.to_yaml(cfg.features, resolve=True).encode())
    signature.update(','.join(cfg.methods).encode())

    for file in files:
        stat = file.stat()
        signature.update(f'{file.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())

    directory = ROOT / cfg.features_dir / split / signature.hexdigest()[:16]

    return directory / 'features.parquet'


def build_dataset(cfg, split, run):
    output_file = dataset_file(cfg, split, run)
    if output_file.is_file():
        return output_file

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open_data(cfg, split) as connection:
        open_candidates(connection, run, cfg.methods)

        connection.execute("""
            CREATE TEMP TABLE feature_candidates AS
            WITH fit_requests AS (
                SELECT DISTINCT
                    c.request_idx
                FROM candidates AS c
                JOIN targets AS t USING (request_idx, item_idx)
            )
            SELECT
                c.*,
                (t.item_idx IS NOT NULL)::INTEGER AS label
            FROM candidates AS c
            SEMI JOIN fit_requests USING (request_idx)
            LEFT JOIN targets AS t USING (request_idx, item_idx)
        """)

        if split == 'train':
            connection.execute("""
                DELETE FROM feature_candidates WHERE request_idx IN (
                    SELECT request_idx
                    FROM feature_candidates
                    GROUP BY request_idx
                    HAVING min(label) = 1
                )
            """)

        connection.execute("""
            CREATE TEMP TABLE feature_requests AS
            SELECT q.*
            FROM requests AS q
            SEMI JOIN feature_candidates USING (request_idx)
        """)

        prepare_aggregates(connection, cfg.features, run)

        for name in cfg.methods:
            connection.execute(f"""
                CREATE TEMP TABLE source_{name} AS
                SELECT s.*
                FROM {name}_candidates AS s
                SEMI JOIN feature_requests USING (request_idx)
            """)

        temporary = output_file.with_name('features.tmp.parquet')
        als = prepare_als(connection, run, cfg.features.als)
        data = feature_data(connection, cfg.features, als)
        
        columns = ['request_idx', 'item_idx', 'label', *cfg.features.columns]
        table = pa.table({name: data[name] for name in columns})
        pq.write_table(table, temporary, compression='zstd')
        temporary.replace(output_file)

    return output_file


def to_matrix(data, columns, dtype, categorical_columns=()):
    categorical = [name for name in columns if name in categorical_columns]
    numerical = [name for name in columns if name not in categorical_columns]
    matrix = np.column_stack([data[name] for name in numerical]).astype(dtype, copy=False)

    if not categorical:
        return matrix
    
    categories = np.column_stack([np.asarray(data[name], dtype='S').astype(object) for name in categorical])

    return FeaturesData(
        num_feature_data=matrix,
        cat_feature_data=categories,
        num_feature_names=numerical,
        cat_feature_names=categorical
    )
