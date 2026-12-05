-- Q: How long does each channel take to reach a decision?
-- SQLite has no MEDIAN(), so the median is added in pandas (src/funnel.py).
SELECT source_channel,
       COUNT(*)                                                         AS candidates,
       ROUND(AVG(days_to_decision), 1)                                  AS avg_days_to_decision,
       SUM(hired)                                                       AS hires,
       -- CASE WHEN keeps only hired candidates inside the average (AVG ignores NULLs)
       ROUND(AVG(CASE WHEN hired = 1 THEN days_to_decision END), 1)     AS avg_days_to_hire
FROM candidates
GROUP BY source_channel
ORDER BY avg_days_to_decision DESC;
