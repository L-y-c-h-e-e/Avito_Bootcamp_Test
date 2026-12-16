HOUR = 3600000000

def prepare(connection, cfg):
    cutoff = connection.sql("""
        SELECT
            min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]
    weights = cfg.event_weights

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE popularity_scores AS
        WITH counts AS (
            SELECT
                item_idx,
                sum(event_count * CASE event_type
                    WHEN 'view' THEN {weights.view}
                    WHEN 'favorite' THEN {weights.favorite}
                    WHEN 'first_text_message' THEN {weights.first_text_message}
                    ELSE 0
                END)::DOUBLE AS score
            FROM events
            WHERE event_time_offset_us >= {cutoff - cfg.history_hours * HOUR}
                AND event_time_offset_us < {cutoff}
            GROUP BY item_idx
        )
        SELECT
            i.item_idx,
            i.microcat_id,
            i.region_id,
            coalesce(c.score, 0) AS score,
            row_number() OVER (
                PARTITION BY i.microcat_id, i.region_id
                ORDER BY coalesce(c.score, 0) DESC, i.item_idx
            )::INTEGER AS popularity_rank
        FROM items_features AS i
        LEFT JOIN counts AS c USING (item_idx)
    """)

    return connection.table('popularity_scores')


def generate(connection, cfg):
    candidates = connection.sql(f"""
        SELECT
            q.request_idx,
            p.item_idx,
            p.score
        FROM batch_requests AS q
        JOIN popular_items AS p USING (microcat_id, region_id)
        WHERE p.popularity_rank <= {cfg.candidate_pool_size}
    """)

    return candidates
