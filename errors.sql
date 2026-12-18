-- All energy values in the source files are kWh. Report errors in MWh.
-- Compute lags before selecting the test period so January 1 has a baseline.
WITH history AS (
    SELECT data, fotovoltaica_kwh AS actual,
           lag(fotovoltaica_kwh) OVER (ORDER BY data) AS previous,
           lag(data) OVER (ORDER BY data) AS previous_date
    FROM daily
), errors AS (
    SELECT data, substr(data, 1, 7) AS month,
           julianday(data) - julianday(previous_date) AS gap_days,
           abs(actual - previous) / 1000.0 AS baseline,
           abs(actual - prediction_kwh) / 1000.0 AS model_error,
           (prediction_kwh - actual) / 1000.0 AS signed_error
    FROM history JOIN predictions USING (data)
    WHERE model = 'HistGradientBoosting'
), periods AS (
    SELECT month AS period, * FROM errors
    UNION ALL SELECT 'All dates', * FROM errors
    UNION ALL SELECT 'Consecutive dates', * FROM errors WHERE gap_days = 1
)
SELECT period, count(*) AS days,
       round(avg(baseline), 2) AS previous_mae,
       round(avg(model_error), 2) AS boosting_mae,
       round(avg(signed_error), 2) AS bias,
       round(100 * (1 - sum(model_error) / sum(baseline)), 1) AS reduction_pct,
       sum(model_error < baseline) AS wins
FROM periods
GROUP BY period ORDER BY period;
