-- Monthly recurring revenue bridge:
-- opening + new + reactivation + expansion + contraction + churn = closing
-- (contraction and churn are negative amounts)
WITH history AS (
    SELECT
        customer_id,
        month,
        mrr,
        LAG(month)  OVER w AS prev_month,
        LAG(mrr)    OVER w AS prev_mrr,
        LEAD(month) OVER w AS next_month
    FROM subscription_months
    WINDOW w AS (PARTITION BY customer_id ORDER BY month)
),
movements AS (
    SELECT
        month,
        CASE
            WHEN prev_month IS NULL THEN 'new'
            WHEN prev_month < month - INTERVAL 1 MONTH THEN 'reactivation'
            WHEN mrr > prev_mrr THEN 'expansion'
            WHEN mrr < prev_mrr THEN 'contraction'
            ELSE 'flat'
        END AS movement,
        -- A returning customer brings back full MRR, not the change since they left.
        CASE
            WHEN prev_month = month - INTERVAL 1 MONTH THEN mrr - prev_mrr
            ELSE mrr
        END AS amount
    FROM history
    UNION ALL
    -- Churn lands in the first month with no active subscription.
    SELECT month + INTERVAL 1 MONTH, 'churn', -mrr
    FROM history
    WHERE (next_month IS NULL OR next_month > month + INTERVAL 1 MONTH)
      AND month < (SELECT MAX(month) FROM subscription_months)
),
monthly AS (
    SELECT
        month,
        COALESCE(SUM(amount) FILTER (movement = 'new'), 0)          AS new_mrr,
        COALESCE(SUM(amount) FILTER (movement = 'reactivation'), 0) AS reactivation_mrr,
        COALESCE(SUM(amount) FILTER (movement = 'expansion'), 0)    AS expansion_mrr,
        COALESCE(SUM(amount) FILTER (movement = 'contraction'), 0)  AS contraction_mrr,
        COALESCE(SUM(amount) FILTER (movement = 'churn'), 0)        AS churn_mrr,
        SUM(amount)                                                 AS net_change
    FROM movements
    GROUP BY month
),
running AS (
    SELECT *, SUM(net_change) OVER (ORDER BY month) AS closing_mrr
    FROM monthly
)
SELECT
    month,
    closing_mrr - net_change AS opening_mrr,
    new_mrr, reactivation_mrr, expansion_mrr, contraction_mrr, churn_mrr,
    closing_mrr,
    (closing_mrr - net_change + expansion_mrr + contraction_mrr + churn_mrr)
        / NULLIF(closing_mrr - net_change, 0) AS net_revenue_retention
FROM running
ORDER BY month;
