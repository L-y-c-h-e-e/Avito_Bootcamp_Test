import gc
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from implicit.cpu.als import AlternatingLeastSquares
from omegaconf import OmegaConf
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

HOUR = 3600000000
ROOT = Path(__file__).resolve().parents[2]


def train(connection, cfg, directory):
    model_file = directory / 'model.npz'
    maps_file = directory / 'maps.npz'
    if model_file.is_file() and maps_file.is_file():
        with np.load(model_file) as model, np.load(maps_file) as maps:
            return model['item_factors'], maps['item_idx']

    cutoff = connection.sql("""
        SELECT min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]
    weights = cfg.event_weights
    data = connection.sql(f"""
        SELECT
            user_idx,
            item_idx,
            sum(event_count * CASE event_type
                WHEN 'view' THEN {weights.view}
                WHEN 'favorite' THEN {weights.favorite}
                WHEN 'first_text_message' THEN {weights.first_text_message}
                ELSE 0
            END)::FLOAT AS weight
        FROM events
        WHERE event_time_offset_us >= {cutoff - cfg.history_hours * HOUR}
            AND event_time_offset_us < {cutoff}
        GROUP BY user_idx, item_idx
        HAVING weight > 0
    """).fetchnumpy()
    user_indices, user_positions = np.unique(data.pop('user_idx'), return_inverse=True)
    item_indices, item_positions = np.unique(data.pop('item_idx'), return_inverse=True)
    values = data.pop('weight')

    np.log1p(values, out=values)
    values *= cfg.alpha
    values += 1
    matrix = csr_matrix(
        (values, (user_positions.astype(np.int32), item_positions.astype(np.int32))),
        shape=(len(user_indices), len(item_indices)),
        dtype=np.float32,
    )
    del data, user_positions, item_positions, values
    gc.collect()
    with threadpool_limits(limits=1, user_api='blas'):
        model = AlternatingLeastSquares(
            factors=cfg.factors,
            regularization=cfg.regularization,
            iterations=cfg.iterations,
            num_threads=cfg.threads,
            dtype=np.float32,
            random_state=cfg.seed,
        )
        model.fit(matrix, show_progress=True)
    del matrix

    np.savez(directory / 'maps.tmp.npz', user_idx=user_indices, item_idx=item_indices)
    (directory / 'maps.tmp.npz').replace(maps_file)
    model.save(str(directory / 'model.tmp.npz'))
    (directory / 'model.tmp.npz').replace(model_file)
    return model.item_factors, item_indices


def find_item_positions(item_indices, item_idx):
    positions = np.searchsorted(item_indices, item_idx)
    valid = positions < len(item_indices)
    valid[valid] = item_indices[positions[valid]] == item_idx[valid]

    return positions, valid


def get_catalog_groups(connection, item_indices):
    catalog = connection.sql("""
        SELECT
            item_idx,
            microcat_id,
            region_id
        FROM items_features
        WHERE region_id IS NOT NULL
    """).fetchnumpy()

    positions, valid = find_item_positions(item_indices, catalog['item_idx'])
    catalog = {name: values[valid] for name, values in catalog.items()}
    positions = positions[valid]

    order = np.lexsort((catalog['item_idx'], catalog['region_id'], catalog['microcat_id']))
    categories = catalog['microcat_id'][order]
    regions = catalog['region_id'][order]
    boundaries = np.flatnonzero((categories[1:] != categories[:-1]) | (regions[1:] != regions[:-1])) + 1

    return catalog, positions, np.split(order, boundaries)


def build_neighbors(connection, cfg, factors, items, file):
    faiss.normalize_L2(factors)
    faiss.omp_set_num_threads(cfg.threads)
    catalog, item_positions, groups = get_catalog_groups(connection, items)

    anchors = defaultdict(list)
    for anchor_item_idx, microcat_id, region_id in connection.sql("""
        SELECT DISTINCT
            anchor_item_idx,
            microcat_id,
            region_id
        FROM requests
    """).fetchall():
        anchors[microcat_id, region_id].append(anchor_item_idx)

    schema = pa.schema([
        ('source_item_idx', pa.int32()),
        ('item_idx', pa.int32()),
        ('score', pa.float32()),
    ])
    with pq.ParquetWriter(str(file), schema, compression='zstd') as writer:
        for group in groups:
            if not len(group):
                continue

            microcat_id = int(catalog['microcat_id'][group[0]])
            region_id = int(catalog['region_id'][group[0]])
            if (microcat_id, region_id) not in anchors:
                continue

            anchor_item_indices = np.asarray(anchors[microcat_id, region_id], dtype=np.int32)
            anchor_positions, valid = find_item_positions(items, anchor_item_indices)
            anchor_item_indices = anchor_item_indices[valid]
            anchor_positions = anchor_positions[valid]

            vectors = np.ascontiguousarray(factors[item_positions[group]], dtype=np.float32)
            index = faiss.IndexFlatIP(cfg.factors)
            index.add(vectors)
            n_neighbors = min(cfg.item_neighbors + 1, len(group))

            for start in range(0, len(anchor_item_indices), cfg.search_batch_size):
                end = start + cfg.search_batch_size
                queries = factors[anchor_positions[start:end]]
                with threadpool_limits(limits=1, user_api='blas'):
                    scores, neighbors = index.search(queries, n_neighbors)

                item_idx = catalog['item_idx'][group[neighbors]].ravel()
                source_item_idx = np.repeat(anchor_item_indices[start:end], n_neighbors)
                scores = scores.ravel()
                keep = source_item_idx != item_idx

                writer.write_table(pa.Table.from_pydict({
                    'source_item_idx': source_item_idx[keep],
                    'item_idx': item_idx[keep],
                    'score': scores[keep],
                }, schema=schema))

            del index, vectors


def cache_info(cfg):
    data_dir = ROOT / cfg.processed_dir
    files = [
        data_dir / 'events' / f'{cfg.eval_split}_events.parquet',
        data_dir / 'features' / f'catalog_{cfg.eval_split}.parquet',
        data_dir / 'targets' / f'{cfg.eval_split}_requests.parquet',
    ]
    sources = {}
    for file in files:
        stat = file.stat()
        sources[str(file.resolve())] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}

    parameters = OmegaConf.to_container(cfg, resolve=True)
    for name in ('processed_dir', 'cache_dir', 'top_k', 'fusion_weight'):
        parameters.pop(name, None)

    signature = {
        'sources': sources,
        'parameters': parameters,
        'code': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory = ROOT / cfg.cache_dir / cfg.eval_split / key[:16]

    return directory, signature


def prepare(connection, cfg):
    directory, signature = cache_info(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / 'neighbors.parquet'

    if not file.is_file():
        memory_limit = connection.sql("SELECT current_setting('memory_limit')").fetchall()[0][0]
        temp_limit = connection.sql("SELECT current_setting('max_temp_directory_size')").fetchall()[0][0]

        try:
            connection.execute("SET memory_limit = '2GB'")
            connection.execute("SET max_temp_directory_size = '12GB'")

            factors, item_indices = train(connection, cfg, directory)
            temporary = directory / 'neighbors.tmp.parquet'
            build_neighbors(connection, cfg, factors, item_indices, temporary)
            temporary.replace(file)
            (directory / 'manifest.json').write_text(json.dumps(signature, indent=2))

            del factors, item_indices
            gc.collect()
        finally:
            connection.execute(f"SET memory_limit = '{memory_limit}'")
            connection.execute(f"SET max_temp_directory_size = '{temp_limit}'")

    connection.read_parquet(str(file)).create_view('als_neighbors', replace=True)
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE als_scores AS
        SELECT *
        FROM als_neighbors
    """)

    return connection.table('als_scores')


def generate(connection, cfg):
    candidates = connection.sql("""
        SELECT
            q.request_idx,
            a.item_idx,
            a.score
        FROM batch_requests AS q
        JOIN als_scores AS a ON a.source_item_idx = q.anchor_item_idx
    """)

    return candidates
