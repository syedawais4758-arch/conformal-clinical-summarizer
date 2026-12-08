from prometheus_client import Counter, Gauge, Histogram

CLAIMS_SCORED = Counter("ccs_claims_scored_total", "Claims scored by the verifier", ["category"])
CLAIMS_FLAGGED = Counter("ccs_claims_flagged_total", "Claims filtered by the conformal threshold", ["category"])
OMISSIONS = Counter("ccs_omissions_total", "Salient source facts missing from summaries")
VERIFY_LATENCY = Histogram("ccs_verify_latency_seconds", "End-to-end verify latency",
                           buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10))
SUPPORT_SCORE = Histogram("ccs_support_score", "Verifier support score", buckets=[i / 10 for i in range(11)])
DRIFT_LOG_MARTINGALE = Gauge("ccs_drift_log_martingale", "log conformal test martingale")
DRIFT_ALARM = Gauge("ccs_drift_alarm", "1 if exchangeability alarm is raised")
