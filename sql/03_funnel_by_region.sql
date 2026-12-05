-- Q: The same funnel, split by region.
WITH reached AS (
    SELECT c.region,
           e.stage_order,
           e.stage,
           COUNT(*) AS candidates
    FROM stage_events e
    JOIN candidates c ON c.candidate_id = e.candidate_id
    GROUP BY c.region, e.stage_order, e.stage
)
SELECT region,
       stage_order,
       stage,
       candidates,
       ROUND(100.0 * candidates / LAG(candidates) OVER (PARTITION BY region ORDER BY stage_order), 1)
           AS pct_from_previous,
       ROUND(100.0 * candidates / FIRST_VALUE(candidates) OVER (PARTITION BY region ORDER BY stage_order), 1)
           AS pct_of_applicants
FROM reached
ORDER BY region, stage_order;
