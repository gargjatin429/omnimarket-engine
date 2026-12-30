MODEL (
    name silver.stg_criteo_impressions,
    kind VIEW,
    owner 'marketplace_eng',
    description 'Zero-copy Silver staging view over full 16.47M Criteo Attribution Bronze impressions.'
);

SELECT
    timestamp,
    uid,
    campaign,
    conversion,
    conversion_timestamp,
    conversion_id,
    attribution,
    click,
    click_pos,
    click_nb,
    cost,
    cpo,
    time_since_last_click,
    cat1,
    cat2,
    cat3,
    cat4,
    cat5,
    cat6,
    cat7,
    cat8,
    cat9
FROM bronze.criteo_impressions;
