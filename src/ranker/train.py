import gc
import json
from pathlib import Path
from time import perf_counter
import duckdb
import hydra
import pyarrow as pa
from catboost import CatBoostRanker, Pool
from omegaconf import DictConfig, OmegaConf
from src.candidates.metrics import generator_metrics
from src.ranker.features import open_data, build_dataset, to_matrix

ROOT = Path(__file__).resolve().parents[2]


def load_pool(file, cfg):
    columns = list(cfg.features.columns)

    with duckdb.connect(':memory:') as connection:
        connection.execute(f'SET threads = {cfg.threads}')
        connection.execute(f"SET memory_limit = '{cfg.memory_limit}'")

        fields = ['request_idx', 'item_idx', 'label', *columns]
        data = connection.read_parquet(str(file)).project(', '.join(fields))
        data = data.order('request_idx, item_idx').fetchnumpy()

    matrix = to_matrix(data, columns, cfg.features.dtype, cfg.features.categorical_columns)
    labels = data['label']
    identifiers = {name: data[name] for name in ['request_idx', 'item_idx']}

    del data
    gc.collect()

    pool = Pool(matrix, label=labels, group_id=identifiers['request_idx'], thread_count=cfg.threads)

    return pool, identifiers


@hydra.main(version_base='1.3', config_path='../../configs/ranker', config_name='train')
def main(cfg: DictConfig) -> None:
    output_dir = ROOT / cfg.output_root
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))

    train_file = build_dataset(cfg, 'train', cfg.train_run)
    val_file = build_dataset(cfg, 'val', cfg.val_run)
    train_pool, train_data = load_pool(train_file, cfg)
    del train_data

    val_pool, val_data = load_pool(val_file, cfg)
    gc.collect()

    model = CatBoostRanker(**OmegaConf.to_container(cfg.model, resolve=True))
    model.fit(train_pool, eval_set=val_pool)

    model.save_model(str(output_dir / 'model.cbm'))
    (output_dir / 'feature_names.json').write_text(json.dumps(model.feature_names_, indent=2))

    scores = model.predict(val_pool, thread_count=cfg.threads)
    del train_pool, val_pool
    gc.collect()

    with open_data(cfg, 'val') as connection:
        connection.register('predictions', pa.table({
            'request_idx': val_data['request_idx'], 
            'item_idx': val_data['item_idx'], 
            'score': scores
        }))
        candidates = connection.read_parquet(str(val_file)).project('request_idx, item_idx, rrf_rank AS rank')

        results = {
            'rrf': generator_metrics(connection, candidates, cfg.metrics),
            'ranker': generator_metrics(connection, connection.table('predictions'), cfg.metrics),
        }
        for report in results.values():
            reports = [report, report['positive_requests']] if cfg.metrics.report_positive_requests else [report]
            for values in reports:
                values.pop('mean_candidates')

        (output_dir / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
