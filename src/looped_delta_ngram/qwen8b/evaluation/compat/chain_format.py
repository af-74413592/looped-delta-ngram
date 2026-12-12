"""Persistent identifiers in released chain inputs, snapshots and training receipts.

These labels are covered by content hashes. Changing them would invalidate
the original input manifest and every state digest in a sealed chain.
"""

CHAIN_PROTOCOL = "seven_task_chain_v2"
INPUT_SCHEMA = "seven_task_chain_8b_inputs_v1"
SEEN_PROTOCOL = "qwen38_seen_support64_v1"
MEAN_SLOT_SCHEMA = "seven_task_chain_mean_slot_state_v1"
BUCKET_DELTA_SCHEMA = "seven_task_chain_bucket_delta_state_v1"
BUCKET_PREPARATION_SCHEMAS = ("bucket_delta_preparation", "bucket_delta_preparation_v1")
