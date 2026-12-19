-- Segment currently active customers on engagement, tenure and spend.
WITH bounds AS (
    SELECT MAX(month) AS last_month FROM subscription_months
),
recent AS (
    SELECT
        s.customer_id,
        AVG(s.sessions) AS avg_sessions_3m,
        ARG_MAX(s.mrr, s.month) AS current_mrr,
        ARG_MAX(s.plan, s.month) AS current_plan
    FROM subscription_months s
    CROSS JOIN bounds b
    WHERE s.month > b.last_month - INTERVAL 3 MONTH
    GROUP BY s.customer_id
    HAVING MAX(s.month) = MAX(b.last_month)
),
lifetime AS (
    SELECT customer_id, COUNT(*) AS active_months, SUM(mrr) AS lifetime_revenue
    FROM subscription_months
    GROUP BY customer_id
),
scored AS (
    SELECT
        r.*, l.active_months, l.lifetime_revenue,
        NTILE(4) OVER (ORDER BY r.avg_sessions_3m, r.customer_id) AS engagement_quartile,
        NTILE(4) OVER (ORDER BY l.lifetime_revenue, r.customer_id) AS value_quartile
    FROM recent r
    JOIN lifetime l USING (customer_id)
)
SELECT
    s.*, c.channel, c.region, c.billing_term,
    CASE
        WHEN active_months <= 3 THEN 'New'
        WHEN engagement_quartile = 1 AND value_quartile >= 3 THEN 'High value at risk'
        WHEN engagement_quartile = 1 THEN 'Low engagement'
        WHEN engagement_quartile = 4 AND value_quartile >= 3 THEN 'Champion'
        ELSE 'Core'
    END AS segment
FROM scored s
JOIN customers c USING (customer_id)
ORDER BY customer_id;
