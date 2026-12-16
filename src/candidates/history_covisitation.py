HOUR = 3600000000


def prepare_seeds(connection, cfg):
    cutoff = connection.sql("""
        SELECT min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE history_covisitation_history AS
        WITH history AS (
            SELECT
                e.user_idx,
                e.item_idx,
                max(e.event_time_offset_us) FILTER (
                    WHERE e.event_type = 'view'
                ) AS last_view_us,
                max(e.event_time_offset_us) FILTER (
                    WHERE e.event_type = 'favorite'
                ) AS last_favorite_us
            FROM events AS e
            SEMI JOIN requests USING (user_idx)
            WHERE e.event_type IN ('view', 'favorite')
                AND e.event_time_offset_us >= {cutoff - cfg.history_hours * HOUR}
                AND e.event_time_offset_us < {cutoff}
            GROUP BY e.user_idx, e.item_idx
        )
        SELECT
            h.*,
            i.microcat_id,
            i.region_id
        FROM history AS h
        JOIN items_features AS i USING (item_idx)
    """)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE history_covisitation_seeds AS
        WITH views AS (
            SELECT
                q.request_idx,
                h.item_idx AS source_item_idx
            FROM requests AS q
            JOIN history_covisitation_history AS h USING (user_idx, microcat_id, region_id)
            WHERE h.item_idx <> q.anchor_item_idx AND h.last_view_us IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY q.request_idx ORDER BY h.last_view_us DESC, h.item_idx
            ) <= {cfg.view_seeds}
        ),
        favorites AS (
            SELECT
                q.request_idx,
                h.item_idx AS source_item_idx
            FROM requests AS q
            JOIN history_covisitation_history AS h USING (user_idx, microcat_id, region_id)
            WHERE h.item_idx <> q.anchor_item_idx AND h.last_favorite_us IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY q.request_idx ORDER BY h.last_favorite_us DESC, h.item_idx
            ) <= {cfg.favorite_seeds}
        )
        SELECT
            request_idx,
            source_item_idx
        FROM views
        UNION
        SELECT
            request_idx,
            source_item_idx
        FROM favorites
        ORDER BY request_idx, source_item_idx
    """)
    connection.execute('DROP TABLE history_covisitation_history')
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE covisitation_sources AS
        SELECT
            anchor_item_idx AS source_item_idx
        FROM requests
        UNION
        SELECT
            source_item_idx
        FROM history_covisitation_seeds
    """)


def prepare(connection, cfg):
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE history_covisitation_scores AS
        WITH neighbors AS (
            SELECT
                c.source_item_idx,
                c.item_idx,
                row_number() OVER (
                    PARTITION BY c.source_item_idx ORDER BY c.score DESC, c.item_idx
                ) AS rank
            FROM covisitation_scores AS c
            SEMI JOIN history_covisitation_seeds USING (source_item_idx)
        )
        SELECT
            source_item_idx,
            item_idx,
            1.0 / ({cfg.rrf_c} + rank) AS score
        FROM neighbors
        WHERE rank <= {cfg.item_neighbors}
    """)
    return connection.table('history_covisitation_scores')


def generate(connection, cfg):
    candidates = connection.sql("""
        SELECT
            s.request_idx,
            c.item_idx,
            sum(c.score) AS score
        FROM history_covisitation_seeds AS s
        SEMI JOIN batch_requests USING (request_idx)
        JOIN history_covisitation_scores AS c USING (source_item_idx)
        GROUP BY s.request_idx, c.item_idx
    """)

    return candidates
