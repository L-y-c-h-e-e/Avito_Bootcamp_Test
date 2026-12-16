def summarize_metrics(connection, metrics, positive_only=False):
    where = "WHERE n_targets > 0" if positive_only else ''
    result = connection.sql(f"""
        SELECT
            coalesce(avg(ndcg), 0) AS "ndcg@{metrics.ndcg_k}",
            coalesce(avg(recall), 0) AS "recall@{metrics.recall_k}",
            coalesce(avg(oracle_ndcg), 0) AS "oracle_ndcg@{metrics.ndcg_k}",
            coalesce(avg(n_candidates), 0) AS mean_candidates
        FROM metric_requests
        {where}
    """)
    return dict(zip(result.columns, result.fetchall()[0]))


def generator_metrics(connection, candidates, metrics):
    candidates.create_view('metric_candidates', replace=True)
    if 'rank' in candidates.columns:
        rank = 'rank'
    else:
        rank = 'row_number() OVER (PARTITION BY request_idx ORDER BY score DESC, item_idx)'
    connection.sql(f"""
        SELECT
            request_idx,
            item_idx,
            {rank} AS rank
        FROM metric_candidates
    """).create_view('metric_ranked', replace=True)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE metric_requests AS
        WITH predictions AS (
            SELECT
                c.request_idx,
                count(*) AS n_candidates,
                count(t.item_idx) AS n_hits,
                count(t.item_idx) FILTER (WHERE c.rank <= {metrics.recall_k}) AS recall_hits,
                coalesce(sum(1.0 / log2(c.rank + 1)) FILTER (
                    WHERE t.item_idx IS NOT NULL AND c.rank <= {metrics.ndcg_k}
                ), 0) AS dcg
            FROM metric_ranked AS c
            LEFT JOIN targets AS t USING (request_idx, item_idx)
            GROUP BY c.request_idx
        ),
        target_counts AS (
            SELECT
                request_idx,
                count(*) AS n_targets
            FROM targets
            GROUP BY request_idx
        ),
        discounts AS (
            SELECT
                position,
                sum(1.0 / log2(position + 1)) OVER (ORDER BY position) AS idcg
            FROM range(1, {metrics.ndcg_k + 1}) AS r(position)
        )
        SELECT
            q.request_idx,
            coalesce(p.n_candidates, 0) AS n_candidates,
            coalesce(t.n_targets, 0) AS n_targets,
            CASE
                WHEN t.n_targets > 0 THEN coalesce(p.dcg, 0) / ideal.idcg
                ELSE {metrics.empty_target_value}
            END AS ndcg,
            CASE
                WHEN t.n_targets > 0 THEN coalesce(p.recall_hits, 0)::DOUBLE / t.n_targets
                ELSE {metrics.empty_target_value}
            END AS recall,
            CASE
                WHEN t.n_targets > 0 THEN coalesce(oracle.idcg, 0) / ideal.idcg
                ELSE {metrics.empty_target_value}
            END AS oracle_ndcg
        FROM requests AS q
        LEFT JOIN predictions AS p USING (request_idx)
        LEFT JOIN target_counts AS t USING (request_idx)
        LEFT JOIN discounts AS ideal ON ideal.position = least(coalesce(t.n_targets, 0), {metrics.ndcg_k})
        LEFT JOIN discounts AS oracle ON oracle.position = least(coalesce(p.n_hits, 0), {metrics.ndcg_k})
    """)

    result = summarize_metrics(connection, metrics)
    if metrics.report_positive_requests:
        result['positive_requests'] = summarize_metrics(connection, metrics, positive_only=True)
    return result


def final_metrics(connection, candidates, metrics):
    result = generator_metrics(connection, candidates, metrics)
    coverage = connection.sql(f"""
        WITH contexts AS (
            SELECT DISTINCT
                microcat_id,
                region_id
            FROM requests
        ),
        catalog AS (
            SELECT
                count(*) AS n_items
            FROM items_features
            JOIN contexts USING (microcat_id, region_id)
        ),
        recommended AS (
            SELECT
                count(DISTINCT item_idx) AS n_items
            FROM metric_ranked
            WHERE rank <= {metrics.ndcg_k}
        )
        SELECT
            coalesce(r.n_items::DOUBLE / nullif(c.n_items, 0), 0)
        FROM recommended AS r
        CROSS JOIN catalog AS c
    """).fetchall()[0][0]
    result[f'catalog_coverage@{metrics.ndcg_k}'] = coverage
    return result
