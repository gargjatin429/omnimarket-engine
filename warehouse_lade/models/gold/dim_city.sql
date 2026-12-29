MODEL (
  name gold.dim_city,
  kind FULL,
  grain (city_code),
  description 'Conformed 5-city geographic dimension for Cainiao-AI/LaDe.'
);

SELECT
    city_code,
    city_name,
    city_name_zh,
    tier_profile
FROM (
    VALUES
        ('hz', 'Hangzhou', '杭州市', 'Tier-1 E-Commerce Hub'),
        ('sh', 'Shanghai', '上海市', 'Tier-1 Megacity'),
        ('cq', 'Chongqing', '重庆市', 'Mountainous Megacity'),
        ('yt', 'Yantai', '烟台市', 'Coastal Mid-Size'),
        ('jl', 'Jilin', '吉林市', 'Northeast Mid-Size')
) AS t (city_code, city_name, city_name_zh, tier_profile);
