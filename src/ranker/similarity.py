import hashlib
import json
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from src.candidates import covisitation

HOUR = 3600000000
ROOT = Path(__file__).resolve().parents[2]
ALS_COLUMNS = ['anchor_als_cosine', 'user_als_dot', 'history_als_max', 'history_als_mean']


def als_directory(run):
    cfg = OmegaConf.load(ROOT / run / 'config.yaml')
    parameters = OmegaConf.to_container(cfg.generators.als, resolve=True)
    for name in ['processed_dir', 'cache_dir', 'top_k', 'fusion_weight']:
        parameters.pop(name, None)

    data_dir = ROOT / cfg.processed_dir
    files = [
        data_dir / 'events' / f'{cfg.eval_split}_events.parquet',
        data_dir / 'features' / f'catalog_{cfg.eval_split}.parquet',
        data_dir / 'targets' / f'{cfg.eval_split}_requests.parquet'
    ]

    sources = {}
    for file in files:
        stat = file.stat()
        sources[str(file.resolve())] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}

    directory = ROOT / cfg.generators.als.cache_dir / cfg.eval_split
    for file in sorted(directory.glob('*/manifest.json')):
        manifest = json.loads(file.read_text())
        if manifest['parameters'] == parameters and manifest['sources'] == sources:
            if (file.parent / 'model.npz').is_file() and (file.parent / 'maps.npz').is_file():
                return file.parent


def prepare_covisitation(connection, run, cfg):
    run_cfg = OmegaConf.load(ROOT / run / 'config.yaml')
    parameters = OmegaConf.to_container(run_cfg.generators.covisitation, resolve=True)

    for name in ['top_k', 'fusion_weight']:
        parameters.pop(name, None)

    signature = hashlib.sha256(Path(covisitation.__file__).read_bytes())
    signature.update(json.dumps(parameters, sort_keys=True).encode())

    directory = ROOT / run_cfg.processed_dir
    files = [
        directory / 'events' / f'{run_cfg.eval_split}_events.parquet',
        directory / 'features' / f'catalog_{run_cfg.eval_split}.parquet',
        directory / 'targets' / f'{run_cfg.eval_split}_requests.parquet'
    ]

    for file in files:
        stat = file.stat()
        signature.update(f'{file.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())

    output_dir = ROOT / cfg.covisitation_cache_dir / run_cfg.eval_split / signature.hexdigest()[:16]
    output_dir.mkdir(parents=True, exist_ok=True)
    file = output_dir / 'scores.parquet'

    if not file.is_file():
        scores = covisitation.prepare(connection, run_cfg.generators.covisitation)
        temporary = output_dir / 'scores.tmp.parquet'
        scores.order('source_item_idx, item_idx').write_parquet(str(temporary), compression='zstd')
        temporary.replace(file)
        connection.execute('DROP TABLE covisitation_scores')

    connection.read_parquet(str(file)).create_view('cached_covis_scores', replace=True)
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE anchor_covis_scores AS
        SELECT c.*
        FROM cached_covis_scores AS c
        SEMI JOIN feature_requests AS q ON q.anchor_item_idx = c.source_item_idx
    """)
    connection.execute('DROP VIEW cached_covis_scores')

    return parameters['history_hours']


def find_positions(indices, values):
    if not len(indices):
        return np.zeros(len(values), dtype=np.int64), np.zeros(len(values), dtype=bool)
    
    positions = np.minimum(np.searchsorted(indices, values), len(indices) - 1)
    valid = indices[positions] == values

    return positions, valid


def prepare_als(connection, run, cfg):
    directory = als_directory(run)

    with np.load(directory / 'model.npz') as model, np.load(directory / 'maps.npz') as maps:
        als = {
            'item_factors': model['item_factors'],
            'user_factors': model['user_factors'],
            'item_idx': maps['item_idx'],
            'user_idx': maps['user_idx']
        }

    als['item_norms'] = np.linalg.norm(als['item_factors'], axis=1)
    als['user_norms'] = np.linalg.norm(als['user_factors'], axis=1)

    cutoff = connection.sql("""
        SELECT
            min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]

    seeds = connection.sql(f"""
        WITH history AS (
            SELECT
                h.user_idx,
                h.item_idx,
                h.last_view_us,
                h.last_favorite_us,
                i.microcat_id,
                i.region_id
            FROM user_item_stats AS h
            JOIN items_features AS i USING (item_idx)
        ),
        views AS (
            SELECT
                q.request_idx,
                h.item_idx,
                h.last_view_us AS timestamp,
                1.0 AS weight
            FROM feature_requests AS q
            JOIN history AS h USING (user_idx, microcat_id, region_id)
            WHERE h.item_idx <> q.anchor_item_idx
                AND h.last_view_us >= {cutoff - cfg.history_hours * HOUR}
            QUALIFY row_number() OVER (
                PARTITION BY q.request_idx ORDER BY h.last_view_us DESC, h.item_idx
            ) <= {cfg.view_seeds}
        ),
        favorites AS (
            SELECT
                q.request_idx,
                h.item_idx,
                h.last_favorite_us AS timestamp,
                {cfg.favorite_weight} AS weight
            FROM feature_requests AS q
            JOIN history AS h USING (user_idx, microcat_id, region_id)
            WHERE h.item_idx <> q.anchor_item_idx
                AND h.last_favorite_us >= {cutoff - cfg.history_hours * HOUR}
            QUALIFY row_number() OVER (
                PARTITION BY q.request_idx ORDER BY h.last_favorite_us DESC, h.item_idx
            ) <= {cfg.favorite_seeds}
        ),
        seeds AS (
            SELECT *
            FROM views
            UNION ALL
            SELECT *
            FROM favorites
        ),
        selected AS (
            SELECT
                request_idx,
                item_idx,
                max(timestamp) AS timestamp,
                max(weight) AS weight
            FROM seeds
            GROUP BY request_idx, item_idx
        )
        SELECT
            request_idx,
            item_idx,
            row_number() OVER (PARTITION BY request_idx ORDER BY item_idx) - 1 AS position,
            weight * exp(-ln(2) * ({cutoff} - timestamp)::DOUBLE / {cfg.half_life_hours * HOUR}) AS weight
        FROM selected
        ORDER BY request_idx, item_idx
    """).fetchnumpy()

    requests = connection.sql("""
        SELECT request_idx
        FROM feature_requests
        ORDER BY request_idx
    """).fetchnumpy()['request_idx']

    als['request_idx'] = requests
    positions, known = find_positions(als['item_idx'], seeds['item_idx'])
    known &= als['item_norms'][positions] > 0
    rows = np.searchsorted(requests, seeds['request_idx'][known])

    als['history_positions'] = np.full((len(requests), cfg.view_seeds + cfg.favorite_seeds), -1, dtype=np.int32)
    als['history_positions'][rows, seeds['position'][known]] = positions[known]
    als['has_history'] = np.any(als['history_positions'] >= 0, axis=1)
    als['history_mean'] = np.zeros((len(requests), als['item_factors'].shape[1]), dtype=np.float32)

    weights = seeds['weight'][known].astype(np.float32)
    positions = positions[known]
    totals = np.zeros(len(requests), dtype=np.float32)

    for start in range(0, len(rows), cfg.score_batch_size):
        end = start + cfg.score_batch_size
        vectors = als['item_factors'][positions[start:end]] / als['item_norms'][positions[start:end], None]
        np.add.at(als['history_mean'], rows[start:end], vectors * weights[start:end, None])
        np.add.at(totals, rows[start:end], weights[start:end])

    np.divide(als['history_mean'], totals[:, None], out=als['history_mean'], where=totals[:, None] > 0)

    return als


def add_als_features(data, als, cfg):
    n_rows = len(data['item_idx'])
    for name in ALS_COLUMNS:
        data[name] = np.zeros(n_rows, dtype=np.float32)

    for start in range(0, n_rows, cfg.score_batch_size):
        end = min(start + cfg.score_batch_size, n_rows)
        part = slice(start, end)

        item_positions, item_known = find_positions(als['item_idx'], data['item_idx'][part])
        anchor_positions, anchor_known = find_positions(als['item_idx'], data['anchor_item_idx'][part])
        user_positions, user_known = find_positions(als['user_idx'], data['user_idx'][part])

        item_norms = als['item_norms'][item_positions]
        anchor_norms = als['item_norms'][anchor_positions]
        item_known &= item_norms > 0
        anchor_known &= anchor_norms > 0
        user_known &= als['user_norms'][user_positions] > 0
        vectors = als['item_factors'][item_positions]

        anchor_dot = np.einsum('ij,ij->i', vectors, als['item_factors'][anchor_positions])
        np.divide(
            anchor_dot, item_norms * anchor_norms,
            out=data['anchor_als_cosine'][part], where=item_known & anchor_known
        )

        user_dot = np.einsum('ij,ij->i', vectors, als['user_factors'][user_positions])
        data['user_als_dot'][part] = np.where(item_known & user_known, user_dot, 0)

        normalized = np.zeros_like(vectors)
        np.divide(vectors, item_norms[:, None], out=normalized, where=item_known[:, None])
        request_positions = np.searchsorted(als['request_idx'], data['request_idx'][part])
        data['history_als_mean'][part] = np.einsum(
            'ij,ij->i', normalized, als['history_mean'][request_positions]
        )

        maximum = np.full(end - start, -np.inf, dtype=np.float32)
        for position in range(als['history_positions'].shape[1]):
            seeds = als['history_positions'][request_positions, position]
            valid = item_known & (seeds >= 0)
            seed_positions = np.maximum(seeds, 0)
            
            dot = np.einsum('ij,ij->i', normalized, als['item_factors'][seed_positions])
            scores = np.zeros(end - start, dtype=np.float32)
            np.divide(dot, als['item_norms'][seed_positions], out=scores, where=valid)
            maximum = np.maximum(maximum, np.where(valid, scores, -np.inf))

        data['history_als_max'][part] = np.where(
            item_known & als['has_history'][request_positions], maximum, 0
        )
