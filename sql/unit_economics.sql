-- Acquisition cost against revenue collected in the first 12 months, by channel.
-- Only customers with a full 12 months of follow-up are included.
WITH eligible AS (
    SELECT *
    FROM customers
    WHERE signup_month <= (SELECT MAX(month) FROM subscription_months) - INTERVAL 11 MONTH
),
revenue AS (
    SELECT e.customer_id, SUM(s.mrr) AS revenue_12m
    FROM eligible e
    JOIN subscription_months s
      ON s.customer_id = e.customer_id
     AND s.month < e.signup_month + INTERVAL 12 MONTH
    GROUP BY e.customer_id
)
SELECT
    e.channel,
    COUNT(*) AS customers,
    AVG(e.acquisition_cost) AS avg_cac,
    AVG(r.revenue_12m) AS avg_revenue_12m,
    SUM(r.revenue_12m) / SUM(e.acquisition_cost) AS revenue_to_cac
FROM eligible e
JOIN revenue r USING (customer_id)
GROUP BY e.channel
ORDER BY revenue_to_cac DESC;
