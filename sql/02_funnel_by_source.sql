-- Q: The same funnel, split by source_channel.
-- Tables: candidates(candidate_id, source_channel, ...), stage_events(candidate_id, stage, stage_order, ...)
WITH reached AS (
    SELECT c.source_channel,
           e.stage_order,
           e.stage,
           COUNT(*) AS candidates
    FROM stage_events e
    JOIN candidates c ON c.candidate_id = e.candidate_id
    GROUP BY c.source_channel, e.stage_order, e.stage
)
SELECT source_channel,
       stage_order,
       stage,
       candidates,
       -- PARTITION BY restarts the window for each channel
       ROUND(100.0 * candidates / LAG(candidates) OVER (PARTITION BY source_channel ORDER BY stage_order), 1)
           AS pct_from_previous,
       ROUND(100.0 * candidates / FIRST_VALUE(candidates) OVER (PARTITION BY source_channel ORDER BY stage_order), 1)
           AS pct_of_applicants
FROM reached
ORDER BY source_channel, stage_order;
