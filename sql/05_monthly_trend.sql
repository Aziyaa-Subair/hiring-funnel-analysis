-- Q: Applications and hires per month (by application month).
SELECT strftime('%Y-%m', application_date)          AS month,
       COUNT(*)                                     AS applications,
       SUM(hired)                                   AS hires,
       ROUND(100.0 * SUM(hired) / COUNT(*), 2)      AS hire_rate_pct
FROM candidates
GROUP BY month
ORDER BY month;
