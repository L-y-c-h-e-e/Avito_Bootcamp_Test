from src.ranker.similarity import prepare_covisitation

HOUR = 3600000000


def prepare_aggregates(connection, cfg, run):
    cutoff = connection.sql("""
        SELECT min(cutoff_us)
        FROM requests
    """).fetchall()[0][0]
    
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE item_stats AS
        SELECT
            item_idx,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 6 * HOUR}
            ), 0) AS item_views_6h,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 24 * HOUR}
            ), 0) AS item_views_24h,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'view'
            ), 0) AS item_views_168h,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'favorite' AND event_time_offset_us >= {cutoff - 6 * HOUR}
            ), 0) AS item_favorites_6h,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'favorite' AND event_time_offset_us >= {cutoff - 24 * HOUR}
            ), 0) AS item_favorites_24h,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'favorite'
            ), 0) AS item_favorites_168h,
            coalesce(sum(event_count) FILTER (
                WHERE event_type = 'first_text_message' AND event_time_offset_us >= {cutoff - 24 * HOUR}
            ), 0) AS item_messages_24h,
            coalesce(sum(event_count) FILTER (WHERE event_type = 'first_text_message'), 0) AS item_messages_168h
        FROM events
        WHERE event_time_offset_us >= {cutoff - 168 * HOUR}
            AND event_time_offset_us < {cutoff}
        GROUP BY item_idx
    """)

    covisitation_hours = prepare_covisitation(connection, run, cfg)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE item_extra_stats AS
        SELECT
            item_idx,
            ({cutoff} - min(event_time_offset_us))::DOUBLE / {HOUR} AS item_first_seen_age,
            ({cutoff} - max(event_time_offset_us))::DOUBLE / {HOUR} AS item_last_seen_age,
            count(DISTINCT user_idx) FILTER (
                WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 24 * HOUR}
            ) AS item_unique_users_24h,
            count(DISTINCT user_idx) FILTER (
                WHERE event_type IN ('view', 'favorite') AND event_time_offset_us >= {cutoff - covisitation_hours * HOUR}
            ) AS item_covis_users
        FROM events
        WHERE event_time_offset_us < {cutoff}
        GROUP BY item_idx
    """)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE user_item_stats AS
        WITH interactions AS (
            SELECT
                e.user_idx,
                e.item_idx,
                coalesce(sum(e.event_count) FILTER (
                    WHERE e.event_type = 'view' AND e.event_time_offset_us >= {cutoff - 24 * HOUR}
                ), 0) AS ui_views_24h,
                coalesce(sum(e.event_count) FILTER (
                    WHERE e.event_type = 'view' AND e.event_time_offset_us >= {cutoff - 72 * HOUR}
                ), 0) AS ui_views_72h,
                coalesce(sum(e.event_count) FILTER (
                    WHERE e.event_type = 'view'
                ), 0) AS user_item_views,
                min(e.event_time_offset_us) FILTER (
                    WHERE e.event_type = 'view'
                ) AS first_view_us,
                max(e.event_time_offset_us) FILTER (
                    WHERE e.event_type = 'view'
                ) AS last_view_us,
                max(e.event_time_offset_us) FILTER (
                    WHERE e.event_type = 'favorite'
                ) AS last_favorite_us,
                min(e.event_time_offset_us) AS first_event_us,
                max(e.event_time_offset_us) AS last_event_us
            FROM events AS e
            SEMI JOIN feature_requests AS q USING (user_idx)
            WHERE e.event_type IN ('view', 'favorite')
                AND e.event_time_offset_us >= {cutoff - cfg.user_item_history_hours * HOUR}
                AND e.event_time_offset_us < {cutoff}
            GROUP BY e.user_idx, e.item_idx
        )
        SELECT
            user_idx,
            item_idx,
            ui_views_24h,
            ui_views_72h,
            user_item_views,
            last_view_us,
            last_favorite_us,
            ({cutoff} - last_event_us)::DOUBLE / {HOUR} AS user_item_age_hours,
            ({cutoff} - last_view_us)::DOUBLE / {HOUR} AS ui_last_view_age,
            ({cutoff} - first_view_us)::DOUBLE / {HOUR} AS ui_first_view_age,
            (last_event_us - first_event_us)::DOUBLE / {HOUR} AS ui_interaction_span,
            CASE
                WHEN last_favorite_us IS NOT NULL 
                    AND (last_view_us IS NULL OR last_favorite_us >= last_view_us)
                THEN 'favorite'
                ELSE 'view'
            END AS ui_last_event_type
        FROM interactions
    """)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE user_stats AS
        SELECT
            e.user_idx,
            sum(e.event_count) AS user_messages_168h
        FROM events AS e
        SEMI JOIN feature_requests AS q USING (user_idx)
        WHERE e.event_type = 'first_text_message'
            AND e.event_time_offset_us >= {cutoff - 168 * HOUR}
            AND e.event_time_offset_us < {cutoff}
        GROUP BY e.user_idx
    """)

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE user_category_stats AS
        SELECT
            e.user_idx,
            e.event_microcat_id AS microcat_id,
            coalesce(sum(e.event_count) FILTER (
                WHERE e.event_type = 'view' AND e.event_time_offset_us >= {cutoff - 24 * HOUR}
            ), 0) AS user_category_views_24h,
            coalesce(sum(e.event_count) FILTER (
                WHERE e.event_type = 'first_text_message'
            ), 0) AS user_category_messages_168h
        FROM events AS e
        SEMI JOIN feature_requests AS q ON q.user_idx = e.user_idx AND q.microcat_id = e.event_microcat_id
        WHERE e.event_time_offset_us >= {cutoff - 168 * HOUR}
            AND e.event_time_offset_us < {cutoff}
        GROUP BY e.user_idx, e.event_microcat_id
    """)

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE item_priors AS
        SELECT
            i.microcat_id,
            coalesce(sum(p.item_messages_24h) / nullif(sum(p.item_views_24h), 0), 0) AS message_prior_24h,
            coalesce(sum(p.item_messages_168h) / nullif(sum(p.item_views_168h), 0), 0) AS message_prior_168h,
            coalesce(sum(p.item_favorites_168h) / nullif(sum(p.item_views_168h), 0), 0) AS favorite_prior
        FROM items_features AS i
        LEFT JOIN item_stats AS p USING (item_idx)
        GROUP BY i.microcat_id
    """)
