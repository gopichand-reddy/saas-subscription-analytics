-- Share of each quarterly signup cohort still active N months after signup.
-- A cohort/month cell appears only when every customer in the cohort could reach it.
WITH cohorts AS (
    SELECT customer_id, signup_month, DATE_TRUNC('quarter', signup_month) AS cohort
    FROM customers
),
sizes AS (
    SELECT cohort, MAX(signup_month) AS latest_signup, COUNT(*) AS cohort_size
    FROM cohorts
    GROUP BY cohort
),
activity AS (
    SELECT
        c.cohort,
        DATE_DIFF('month', c.signup_month, s.month) AS months_since_signup,
        COUNT(DISTINCT s.customer_id) AS active_customers
    FROM cohorts c
    JOIN subscription_months s USING (customer_id)
    GROUP BY ALL
)
SELECT
    a.cohort,
    z.cohort_size,
    a.months_since_signup,
    a.active_customers,
    a.active_customers / z.cohort_size AS retention
FROM activity a
JOIN sizes z USING (cohort)
WHERE a.months_since_signup <= DATE_DIFF(
    'month', z.latest_signup, (SELECT MAX(month) FROM subscription_months))
ORDER BY a.cohort, a.months_since_signup;
