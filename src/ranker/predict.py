import json
from pathlib import Path
import hydra
import numpy as np
import pyarrow as pa
from catboost import CatBoostRanker
from omegaconf import DictConfig, OmegaConf
from src.candidates.metrics import final_metrics
from src.ranker.aggregates import prepare_aggregates
from src.ranker.features import open_data, open_candidates, prepare_batch, feature_data, to_matrix
from src.ranker.similarity import prepare_als

ROOT = Path(__file__).resolve().parents[2]


def predict_candidates(connection, model, cfg, model_cfg, output_dir):
    directory = output_dir / 'predictions'
    directory.mkdir(parents=True, exist_ok=True)

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE feature_requests AS
        SELECT *
        FROM requests
    """)

    run = cfg.candidates_run
    prepare_aggregates(connection, model_cfg.features, run)
    als = prepare_als(connection, run, model_cfg.features.als)

    last_request_idx = connection.sql("""
        SELECT max(request_idx)
        FROM requests
    """).fetchall()[0][0]

    files = []
    for start in range(1, last_request_idx + 1, cfg.batch_size):
        end = start + cfg.batch_size
        prepare_batch(connection, model_cfg.methods, start, end)
        data = feature_data(connection, model_cfg.features, als)

        if len(data['item_idx']):
            matrix = to_matrix(
                data, 
                model_cfg.features.columns, 
                model_cfg.features.dtype,
                model_cfg.features.categorical_columns
            )
            scores = model.predict(matrix, thread_count=cfg.threads)
            del matrix
        else:
            scores = np.empty(0)

        connection.register('batch_predictions', pa.table({
            'request_idx': data['request_idx'], 
            'item_idx': data['item_idx'], 
            'score': scores
        }))

        predictions = connection.sql("""
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY request_idx ORDER BY score DESC, item_idx
                )::INTEGER AS rank
            FROM batch_predictions
            ORDER BY request_idx, rank
        """)

        file = directory / f'part_{start:09d}.parquet'
        predictions.write_parquet(str(file), compression='zstd')
        files.append(str(file))

        connection.unregister('batch_predictions')
        del data, scores

    del als

    tables = [
        'user_stats',
        'item_stats', 
        'item_priors', 
        'user_item_stats', 
        'item_extra_stats', 
        'user_category_stats', 
        'anchor_covis_scores'
    ]
    for name in tables:
        connection.execute(f'DROP TABLE {name}')

    return connection.read_parquet(files)


def evaluate(connection, predictions, metrics):
    return {
        'rrf': final_metrics(connection, connection.table('candidates'), metrics),
        'ranker': final_metrics(connection, predictions, metrics),
    }


def write_answer(connection, predictions, file, top_k, requests_file=None):
    predictions.create_view('predictions', replace=True)
    request_filter = ''

    if requests_file is not None:
        connection.read_parquet(str(requests_file)).create_view('submission_requests', replace=True)
        request_filter = """
            WHERE q.request_id IN (
                SELECT request_id
                FROM submission_requests
            )
        """

    answer = connection.sql(f"""
        SELECT
            q.request_id,
            coalesce(string_agg(i.item_id::VARCHAR, ' ' ORDER BY p.rank), '') AS item_ids
        FROM requests AS q
        LEFT JOIN predictions AS p ON p.request_idx = q.request_idx AND p.rank <= {top_k}
        LEFT JOIN item_map AS i ON i.item_idx = p.item_idx
        {request_filter}
        GROUP BY q.request_idx, q.request_id
        ORDER BY q.request_idx
    """)

    file.parent.mkdir(parents=True, exist_ok=True)
    answer.write_csv(str(file), header=True)


@hydra.main(version_base='1.3', config_path='../../configs/ranker', config_name='predict')
def main(cfg: DictConfig) -> None:
    model_dir = ROOT / cfg.model_dir
    model_cfg = OmegaConf.load(model_dir / 'config.yaml')
    model_cfg.features.columns = json.loads((model_dir / 'feature_names.json').read_text())

    model = CatBoostRanker()
    model.load_model(str(model_dir / 'model.cbm'))

    output_dir = ROOT / cfg.output_root
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))

    with open_data(cfg, cfg.eval_split) as connection:
        open_candidates(connection, cfg.candidates_run, model_cfg.methods)
        predictions = predict_candidates(connection, model, cfg, model_cfg, output_dir)

        if cfg.eval_split != 'test':
            results = evaluate(connection, predictions, cfg.metrics)
            (output_dir / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False))

        answer_file = ROOT / cfg.answer_file
        if cfg.eval_split == 'test':
            write_answer(connection, predictions, ROOT / cfg.answer_extra_file, cfg.top_k)
            write_answer(connection, predictions, answer_file, cfg.top_k, ROOT / cfg.raw_dir / 'requests.parquet')
        else:
            write_answer(connection, predictions, answer_file, cfg.top_k)


if __name__ == '__main__':
    main()
