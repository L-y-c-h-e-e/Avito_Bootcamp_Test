def prepare_contacts(connection):
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE contacts AS
        SELECT
            e.user_idx,
            e.item_idx,
            min(e.event_time_offset_us) AS first_message_us
        FROM events AS e
        SEMI JOIN requests USING (user_idx)
        WHERE e.event_type = 'first_text_message'
        GROUP BY e.user_idx, e.item_idx
    """)


def filter_candidates(connection, candidates, top_k):
    filtered = connection.sql(f"""
        WITH candidates AS ({candidates.sql_query()}),
        eligible AS (
            SELECT
                c.request_idx,
                c.item_idx,
                max(c.score) AS score
            FROM candidates AS c
            JOIN batch_requests AS q USING (request_idx)
            JOIN items_features AS i USING (item_idx)
            ANTI JOIN contacts AS p ON p.user_idx = q.user_idx AND p.item_idx = c.item_idx
                AND p.first_message_us < q.cutoff_us
            WHERE c.item_idx <> q.anchor_item_idx
                AND i.microcat_id = q.microcat_id
                AND i.region_id = q.region_id
            GROUP BY c.request_idx, c.item_idx
        )
        SELECT
            request_idx,
            item_idx,
            score,
            row_number() OVER (
                PARTITION BY request_idx
                ORDER BY score DESC, item_idx
            ) AS rank
        FROM eligible
        QUALIFY rank <= {top_k}
        ORDER BY request_idx, score DESC, item_idx
    """)
    return filtered
