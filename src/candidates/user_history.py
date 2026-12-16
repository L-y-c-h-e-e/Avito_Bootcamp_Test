HOUR = 3600000000

def prepare(connection, cfg):
    cutoff = connection.sql("""
        SELECT min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]

    event_types = ', '.join(f"'{event}'" for event in cfg.event_types)
    window = cfg.history_hours * HOUR

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE user_history_scores AS
        WITH history AS (
            SELECT
                e.user_idx,
                e.item_idx,
                max(e.event_time_offset_us) AS last_event_us,
                bool_or(e.event_type = 'favorite') AS has_favorite
            FROM events AS e
            SEMI JOIN requests USING (user_idx)
            WHERE e.event_type IN ({event_types})
                AND e.event_time_offset_us >= {cutoff - window}
                AND e.event_time_offset_us < {cutoff}
            GROUP BY e.user_idx, e.item_idx
        )
        SELECT
            h.user_idx,
            h.item_idx,
            i.microcat_id,
            i.region_id,
            {cfg.favorite_bonus} * h.has_favorite::INTEGER
                + 1.0 - ({cutoff} - h.last_event_us)::DOUBLE / {window} AS score
        FROM history AS h
        JOIN items_features AS i USING (item_idx)
    """)

    return connection.table('user_history_scores')


def generate(connection, cfg):
    candidates = connection.sql("""
        SELECT
            q.request_idx,
            h.item_idx,
            h.score
        FROM batch_requests AS q
        JOIN user_history_scores AS h USING (user_idx, microcat_id, region_id)
    """)

    return candidates
