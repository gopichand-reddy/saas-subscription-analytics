-- Monthly churn rate by usage, billing term and channel.
-- The final month is excluded because its churn is not yet observable.
WITH observed AS (
    SELECT
        s.*, c.channel, c.billing_term,
        COALESCE(
            LEAD(s.month) OVER (PARTITION BY s.customer_id ORDER BY s.month)
                > s.month + INTERVAL 1 MONTH, TRUE
        )::INT AS churned_next_month
    FROM subscription_months s
    JOIN customers c USING (customer_id)
    QUALIFY s.month < (SELECT MAX(month) FROM subscription_months)
),
labelled AS (
    SELECT 'Sessions per month' AS driver,
           CASE WHEN sessions < 5 THEN '0 to 4' WHEN sessions < 10 THEN '5 to 9'
                WHEN sessions < 20 THEN '10 to 19' ELSE '20+' END AS level,
           CASE WHEN sessions < 5 THEN 1 WHEN sessions < 10 THEN 2
                WHEN sessions < 20 THEN 3 ELSE 4 END AS sort_order,
           churned_next_month
    FROM observed
    UNION ALL
    SELECT 'Billing term', billing_term, 1, churned_next_month FROM observed
    UNION ALL
    SELECT 'Channel', channel, 1, churned_next_month FROM observed
)
SELECT
    driver,
    level,
    COUNT(*) AS customer_months,
    AVG(churned_next_month) AS monthly_churn_rate
FROM labelled
GROUP BY driver, level, sort_order
ORDER BY driver, sort_order, level;
