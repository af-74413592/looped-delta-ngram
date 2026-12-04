"""Identity readers for previously frozen evaluation manifests."""
def is_natural_drift_plan(plan):
    return plan.get("schema") in ("natural_drift_plan", "v5_natural_drift_plan_v1", "v6_natural_drift_plan_v2", "bucket_delta_natural_drift_plan_v1")
