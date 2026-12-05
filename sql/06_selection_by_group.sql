-- Q: For each stage transition and each group, how many entered the stage and how many passed?
-- Feeds the four-fifths (adverse impact) check in src/adverse_impact.py.
-- {where} is replaced by optional dashboard filters (e.g. WHERE c.region = 'EMEA').
WITH furthest AS (
    SELECT c.candidate_id, c.gender, c.region, MAX(e.stage_order) AS max_stage
    FROM candidates c
    JOIN stage_events e ON e.candidate_id = c.candidate_id
    {where}
    GROUP BY c.candidate_id, c.gender, c.region
),
by_group AS (                      -- stack gender and region into one long table
    SELECT 'gender' AS dimension, gender AS grp, max_stage FROM furthest
    UNION ALL
    SELECT 'region', region, max_stage FROM furthest
),
transitions(from_order, transition) AS (
    VALUES (1, 'Applied → Screened'),
           (2, 'Screened → Assessment'),
           (3, 'Assessment → Interview'),
           (4, 'Interview → Offer'),
           (5, 'Offer → Hired')
)
SELECT g.dimension,
       g.grp                                 AS "group",
       t.from_order,
       t.transition,
       SUM(g.max_stage >= t.from_order)      AS entered,
       SUM(g.max_stage >= t.from_order + 1)  AS passed
FROM by_group g
CROSS JOIN transitions t
GROUP BY g.dimension, g.grp, t.from_order, t.transition
ORDER BY g.dimension, t.from_order, g.grp;
