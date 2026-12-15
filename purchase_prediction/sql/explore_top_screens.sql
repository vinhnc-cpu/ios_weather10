-- Top screen names by total views và avg duration
-- Chạy query này để xác định màn hình chính → thêm vào feature mart
-- Source: ios_weather10_ga4_staging_flat

SELECT
    ep_screen_name,
    count()                                     AS total_views,
    countDistinct(user_pseudo_id)               AS unique_users,
    round(avg(ep_duration), 1)                  AS avg_duration_sec,
    round(sum(ep_duration) / 3600, 1)           AS total_hours,
    round(100.0 * count() / sum(count()) OVER(), 2) AS pct_views
FROM ios_weather10.ios_weather10_ga4_staging_flat
WHERE event_name = 'screen_view_ev'
  AND event_date >= today() - 30
  AND ep_screen_name != ''
GROUP BY ep_screen_name
ORDER BY total_views DESC
LIMIT 30;
