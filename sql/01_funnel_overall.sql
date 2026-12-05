-- Q: How many candidates reach each stage, and what % move on from the previous stage?
-- Tables: stage_events(candidate_id, stage, stage_order, entered_date)
WITH reached AS (
    SELECT stage_order,
           stage,
           COUNT(DISTINCT candidate_id) AS candidates
    FROM stage_events
    GROUP BY stage_order, stage
)
SELECT stage_order,
       stage,
       candidates,
       -- LAG looks at the previous row (the previous stage) in stage order
       ROUND(100.0 * candidates / LAG(candidates) OVER (ORDER BY stage_order), 1)          AS pct_from_previous,
       ROUND(100.0 * candidates / FIRST_VALUE(candidates) OVER (ORDER BY stage_order), 1)  AS pct_of_applicants,
       LAG(candidates) OVER (ORDER BY stage_order) - candidates                            AS lost_from_previous
FROM reached
ORDER BY stage_order;
