HOUR = 3600000000

def prepare(connection, cfg, source_items=None):
    cutoff = connection.sql("""
        SELECT min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]
    event_types = ', '.join(f"'{event}'" for event in cfg.event_types)
    if source_items:
        sources = f"""
            SELECT source_item_idx
            FROM {source_items}
        """
    else:
        sources = """
            SELECT anchor_item_idx AS source_item_idx
            FROM requests
        """

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE covis_history AS
        SELECT
            user_idx,
            item_idx,
            max(event_time_offset_us) AS last_event_us
        FROM events
        WHERE event_type IN ({event_types})
            AND event_time_offset_us >= {cutoff - cfg.history_hours * HOUR}
            AND event_time_offset_us < {cutoff}
        GROUP BY user_idx, item_idx
    """)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE covis_groups AS
        SELECT
            h.user_idx,
            h.item_idx,
            h.last_event_us,
            i.microcat_id,
            i.region_id
        FROM covis_history AS h
        JOIN items_features AS i USING (item_idx)
        SEMI JOIN requests USING (microcat_id, region_id)
        QUALIFY row_number() OVER (
            PARTITION BY h.user_idx, i.microcat_id, i.region_id
            ORDER BY h.last_event_us DESC, h.item_idx
        ) <= {cfg.max_group_items}
    """)
    connection.execute('DROP TABLE covis_history')

    parts = []
    for step in range(1, cfg.event_neighbors + 1):
        parts.append(f"""
            SELECT
                user_idx,
                item_idx AS source_item_idx,
                lead(item_idx, {step}) OVER sequence AS item_idx,
                lead(last_event_us, {step}) OVER sequence - last_event_us AS gap_us
            FROM covis_groups
            WINDOW sequence AS (
                PARTITION BY user_idx, microcat_id, region_id
                ORDER BY last_event_us, item_idx
            )
        """)
    reverse = """
        UNION ALL
        SELECT
            user_idx,
            item_idx,
            source_item_idx
        FROM pairs
    """ if cfg.symmetric else ''
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE covisitation_scores AS
        WITH neighbors AS ({' UNION ALL '.join(parts)}),
        pairs AS (
            SELECT
                user_idx,
                source_item_idx,
                item_idx
            FROM neighbors
            WHERE item_idx IS NOT NULL AND gap_us <= {cfg.max_pair_gap_hours * HOUR}
        ),
        directed AS (
            SELECT
                user_idx,
                source_item_idx,
                item_idx
            FROM pairs
            {reverse}
        )
        SELECT
            p.source_item_idx,
            p.item_idx,
            count(DISTINCT p.user_idx)::DOUBLE AS score
        FROM directed AS p
        SEMI JOIN ({sources}) AS q ON q.source_item_idx = p.source_item_idx
        GROUP BY p.source_item_idx, p.item_idx
        QUALIFY row_number() OVER (
            PARTITION BY p.source_item_idx
            ORDER BY count(DISTINCT p.user_idx) DESC, p.item_idx
        ) <= {cfg.item_neighbors}
    """)
    connection.execute('DROP TABLE covis_groups')

    return connection.table('covisitation_scores')


def generate(connection, cfg):
    candidates = connection.sql("""
        SELECT
            q.request_idx,
            c.item_idx,
            c.score
        FROM batch_requests AS q
        JOIN covisitation_scores AS c ON c.source_item_idx = q.anchor_item_idx
    """)

    return candidates
