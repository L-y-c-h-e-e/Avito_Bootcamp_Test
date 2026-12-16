import hashlib
import json
from inspect import getsource
from pathlib import Path
import duckdb
import hydra
from omegaconf import DictConfig, OmegaConf
from src.candidates import popularity, user_history, covisitation, als, history_covisitation
from src.candidates.filtering import filter_candidates, prepare_contacts
from src.candidates.metrics import generator_metrics, final_metrics
from src.data.manifest import check

ROOT = Path(__file__).resolve().parents[2]
GENERATORS = {
    'als': als,
    'popularity': popularity,
    'user_history': user_history,
    'covisitation': covisitation,
    'history_covisitation': history_covisitation
}


def open_data(cfg):
    data_dir = ROOT / cfg.processed_dir
    split = cfg.eval_split
    connection = duckdb.connect(":memory:")
    connection.execute(f"SET threads = {cfg.threads}")
    connection.execute(f"SET memory_limit = '{cfg.memory_limit}'")
    connection.execute('SET preserve_insertion_order = false')
    connection.execute("SET enable_progress_bar = true")
    connection.execute("SET progress_bar_time = 2000")

    files = {
        'events': data_dir / 'events' / f'{split}_events.parquet',
        'requests': data_dir / 'targets' / f'{split}_requests.parquet',
        'items_features': data_dir / 'features' / f'catalog_{split}.parquet',
        'item_map': data_dir / 'features' / 'items.parquet'
    }

    if split != 'test':
        files['targets'] = data_dir / 'targets' / f'{split}_targets.parquet'

    for name, file in files.items():
        connection.read_parquet(str(file)).create_view(name)

    return connection


def prepare_popularity(connection, cfg):
    method = cfg.generators.popularity
    data_dir = ROOT / cfg.processed_dir
    sources = {}
    files = [
        data_dir / 'events' / f'{cfg.eval_split}_events.parquet',
        data_dir / 'features' / f'catalog_{cfg.eval_split}.parquet'
    ]
    for file in files:
        stat = file.stat()
        sources[str(file.resolve())] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    signature = {
        'sources': sources,
        'cutoff_us': connection.sql("""
            SELECT min(cutoff_us)
            FROM requests
        """).fetchall()[0][0],
        'history_hours': method.history_hours,
        'event_weights': OmegaConf.to_container(method.event_weights, resolve=True),
        'hour_us': popularity.HOUR,
        'code': hashlib.sha256(getsource(popularity.prepare).encode()).hexdigest()
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory = ROOT / cfg.cache_dir / 'popularity' / cfg.eval_split / key[:16]
    file = directory / 'scores.parquet'
    if not check(directory, ['scores.parquet'], signature):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'manifest.json').unlink(missing_ok=True)

        scores = popularity.prepare(connection, method)
        scores.write_parquet(str(file), compression='zstd')

        connection.execute('DROP TABLE popularity_scores')
        manifest = {'signature': signature, 'generation': key}
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    connection.read_parquet(str(file)).create_view('popular_items', replace=True)


def fuse_candidates(connection, methods, cfg):
    parts = []
    for name in methods:
        weight = float(cfg.generators[name].fusion_weight)
        parts.append(f"""
            SELECT
                request_idx,
                item_idx,
                {weight} / ({cfg.fusion.rrf_c} + rank) AS contribution
            FROM {name}_candidates
        """)
    scores = connection.sql(f"""
        WITH candidates AS ({' UNION ALL '.join(parts)}),
        scored AS (
            SELECT
                request_idx,
                item_idx,
                sum(contribution) AS score
            FROM candidates
            GROUP BY request_idx, item_idx
        )
        SELECT
            request_idx,
            item_idx,
            score,
            row_number() OVER (
                PARTITION BY request_idx ORDER BY score DESC, item_idx
            ) AS rank
        FROM scored
        QUALIFY rank <= {cfg.top_k}
        ORDER BY request_idx, score DESC, item_idx
    """)

    return scores


def generate_batches(connection, cfg, name, directory, batch_starts):
    method = cfg.generators[name]
    directory.mkdir(exist_ok=True)

    for start in batch_starts:
        end = start + cfg.batch_size
        connection.execute(f"""
            CREATE OR REPLACE TEMP TABLE batch_requests AS
            SELECT *
            FROM requests
            WHERE request_idx >= {start} AND request_idx < {end}
        """)

        candidates = GENERATORS[name].generate(connection, method)
        connection.execute(f"""
            CREATE OR REPLACE TEMP TABLE batch_candidates AS {candidates.sql_query()}
        """)
        candidates = filter_candidates(connection, connection.table('batch_candidates'), method.top_k)

        file = directory / f'part_{start:09d}.parquet'
        candidates.write_parquet(str(file), compression='zstd')
        connection.execute('DROP TABLE batch_candidates')

    files = [str(directory / f'part_{start:09d}.parquet') for start in batch_starts]
    candidates = connection.read_parquet(files)
    candidates.create_view(f'{name}_candidates', replace=True)

    return candidates


def generate_candidates(connection, cfg, output_dir, batch_starts):
    results = {}
    history_enabled = 'history_covisitation' in cfg.methods
    covisitation_methods = [
        name for name in cfg.methods
        if name in ('covisitation', 'history_covisitation')
    ]

    for name in cfg.methods:
        method = cfg.generators[name]

        if name == 'popularity':
            prepare_popularity(connection, cfg)

        elif name in covisitation_methods:
            if name == covisitation_methods[0]:
                source_items = None
                if history_enabled:
                    history_covisitation.prepare_seeds(connection, cfg.generators.history_covisitation)
                    source_items = 'covisitation_sources'
                covisitation.prepare(connection, cfg.generators.covisitation, source_items)

            if name == 'history_covisitation':
                history_covisitation.prepare(connection, method)

        else:
            GENERATORS[name].prepare(connection, method)

        candidates = generate_batches(connection, cfg, name, output_dir / name, batch_starts)
        if cfg.eval_split != 'test':
            results[name] = generator_metrics(connection, candidates, cfg.metrics)

        if name not in ('popularity', 'covisitation'):
            connection.execute(f'DROP TABLE {name}_scores')

        if name in covisitation_methods and name == covisitation_methods[-1]:
            connection.execute('DROP TABLE covisitation_scores')
            if history_enabled:
                connection.execute('DROP TABLE history_covisitation_seeds')
                connection.execute('DROP TABLE covisitation_sources')

    return results


def combine_candidates(connection, cfg, output_dir, batch_starts):
    directory = output_dir / 'combined'
    directory.mkdir(exist_ok=True)

    for start in batch_starts:
        for name in cfg.methods:
            file = output_dir / name / f'part_{start:09d}.parquet'
            connection.read_parquet(str(file)).create_view(f'{name}_candidates', replace=True)

        combined = fuse_candidates(connection, cfg.methods, cfg)
        file = directory / f'part_{start:09d}.parquet'
        combined.write_parquet(str(file), compression='zstd')

    files = [str(directory / f'part_{start:09d}.parquet') for start in batch_starts]

    return connection.read_parquet(files)


@hydra.main(
    version_base='1.3',
    config_path='../../configs/candidates',
    config_name='evaluate',
)
def main(cfg: DictConfig) -> None:
    output_dir = ROOT / cfg.output_root
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))

    with open_data(cfg) as connection:
        prepare_contacts(connection)
        last_request_idx = connection.sql("""
            SELECT max(request_idx)
            FROM requests
        """).fetchall()[0][0]

        batch_starts = range(1, last_request_idx + 1, cfg.batch_size)
        results = generate_candidates(connection, cfg, output_dir, batch_starts)

        combined = combine_candidates(connection, cfg, output_dir, batch_starts)

        if cfg.eval_split != 'test':
            results['combined'] = final_metrics(connection, combined, cfg.metrics)
            (output_dir / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
