MODEL (
  name gold.dim_h3_zone,
  kind FULL,
  grain (city_code, h3_res8),
  description 'Conformed Uber H3 Res-8 geospatial zone dimension enriched with EPSG:3857->H3 road-network features.'
);

WITH order_h3 AS (
    SELECT
        city_code,
        h3_res8,
        ANY_VALUE(h3_res7) AS h3_res7,
        COUNT(*)::BIGINT AS total_orders,
        COUNT(DISTINCT courier_id)::BIGINT AS distinct_couriers,
        COUNT(DISTINCT aoi_id)::BIGINT AS distinct_aois
    FROM silver.int_lade_business_dwell
    GROUP BY 1, 2
),

roads_agg AS (
    SELECT
        city_code,
        h3_res8,
        SUM(road_segment_count)::BIGINT AS road_segment_count,
        SUM(major_road_segments)::BIGINT AS major_road_segments,
        SUM(service_road_segments)::BIGINT AS service_road_segments,
        SUM(bridge_tunnel_segments)::BIGINT AS bridge_tunnel_segments,
        SUM(oneway_segments)::BIGINT AS oneway_segments
    FROM bronze.lade_roads_h3
    GROUP BY 1, 2
)

SELECT
    o.city_code,
    o.h3_res8,
    o.h3_res7,
    o.total_orders,
    o.distinct_couriers,
    o.distinct_aois,
    COALESCE(r.road_segment_count, 0)::BIGINT AS road_segment_count,
    COALESCE(r.major_road_segments, 0)::BIGINT AS major_road_segments,
    COALESCE(r.service_road_segments, 0)::BIGINT AS service_road_segments,
    COALESCE(r.bridge_tunnel_segments, 0)::BIGINT AS bridge_tunnel_segments,
    COALESCE(r.oneway_segments, 0)::BIGINT AS oneway_segments,
    CASE
        WHEN COALESCE(r.road_segment_count, 0) > 0
            THEN CAST(r.major_road_segments AS DOUBLE) / CAST(r.road_segment_count AS DOUBLE)
        ELSE 0.0
    END AS major_road_share,
    CASE
        WHEN COALESCE(r.road_segment_count, 0) > 0
            THEN CAST(r.bridge_tunnel_segments AS DOUBLE) / CAST(r.road_segment_count AS DOUBLE)
        ELSE 0.0
    END AS bridge_tunnel_share
FROM order_h3 AS o
LEFT JOIN roads_agg AS r
    ON o.city_code = r.city_code
    AND o.h3_res8 = r.h3_res8;
