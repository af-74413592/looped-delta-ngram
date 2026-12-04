"""Registered archived curriculum identities and model-free legacy decoding."""
from __future__ import annotations

import hashlib
import json

QA_MANIFEST_SHA256 = "5cffe797b5cf54881af8abc444fc18dc9809acd5564de61668a9fea1e38ccc7a"
JOINT_MANIFEST_SHA256 = "b632f85b42a702bcebf090d678ca0db594e9769913315723862be9daafa6037d"
JOINT_SCHEDULE_SHA256 = "b5d55fb01402ccef4c1881b2e35bf65108d555c46d2aaafa18e13a597745763c"
WORLDS_INDEX_SHA256 = "ef8367c7e948513615cef7670dd151b58432ab11676a72d05b8be882dd505153"
EXPORTED_DATASET_SHA256 = "f3a039d3f1022841c0b494d59cbc9a2d18a8664ac3ebda8e8dda840f7bef4ce3"
PROTOCOL_SHA256 = "548c7d2b4aa5218d7f1604b0c85c19696f76082f077317ba2f53e7b0bb123aa9"
INITIAL_WRITER_SHA256 = "dd746d9993d303fe67873cd8e9a8f2380b93f0fb6ac5315796150da39705f846"
ARTIFACTS = {
    "model_manifest": "46694cfdfde3f7d7bcb4b574ba7d3e5c8fa66aaba17fcb1537c792746e2c9634",
    "tokenizer_verification": "abbc88814696081b3b940fd73293a3c558334a6eea313a035d69a3d798c46a0b",
    "pool_calibration": "11330a0f052f218b31d75d7b05dda4db2c9bec827d7600b3c8492042e8452878",
    "cap_calibration": "c8717f2aea5ef0e61a4d9460d1c06bf4ef0eab05ef7cb9b8a74b1c2adfb7c1e2",
    "frequencies": "c18a54e4b07f8f76d4c9b0d473cd75f12766ae1e67877fe360657fff0b1a541d",
}
COURSE = {"updates": 48322, "qa_updates": 38657, "raw_updates": 9665,
          "validation_questions": 320, "validation_strata": 10}
TOKENIZER_FILE_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
TOKENIZER_IDENTITY = "sha256:a16266e484609c26c2ef6872be35e69733d4d80b6942fe588afc0109538dc337"
SCHEMAS = {
    "qa_manifest": ("v75_frozen_slim_inputs_v1", "mean_slot_frozen_qa_inputs"),
    "qa_schedule": ("v75_slim_qa_schedule_v1", "mean_slot_qa_schedule"),
    "curriculum": ("v75_slim_curriculum_v1", "mean_slot_curriculum"),
    "component": ("v75_extra_train_component_v1", "mean_slot_train_component"),
    "joint_manifest": ("v7_joint_qa_raw_inputs_v1", "mean_slot_joint_inputs"),
    "joint_schedule": ("v7_joint_qa_raw_schedule_v1", "mean_slot_joint_schedule"),
    "raw_manifest": ("v7_raw_lm_inputs_v1", "raw_lm_inputs"),
    "raw_episode": ("v7_raw_lm_episode_v1", "raw_lm_episode"),
    "validation_plan": ("v7_fixed_validation_plan_v2", "mean_slot_validation_plan"),
    "world_index": ("bucket_delta_jsonl_index_v1", "bucket_delta_jsonl_index"),
}


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf8")).hexdigest()


def require_schema(value, kind):
    if not isinstance(value, dict) or value.get("schema") not in SCHEMAS[kind]:
        raise ValueError("unsupported frozen " + kind + " schema")


def normalize_architecture(value):
    if value not in (None, "mean_slot", "mean_slot_training", "v8_clean_8b_training_v1"):
        raise ValueError("configuration is not the single-row mean method")
    return "mean_slot"


def validation_revision_matches(plan):
    if plan.get("schema") == SCHEMAS["validation_plan"][0]:
        return plan.get("data_revision") == "v7_independent_facts_v2"
    return plan.get("data_revision") in (None, "independent_facts")


def joint_schedule_schema(manifest):
    return SCHEMAS["joint_schedule"][SCHEMAS["joint_manifest"].index(manifest["schema"])]


def raw_episode_identifier(document, start, end, *, legacy=True):
    return ("v7:raw:" if legacy else "raw:") + canonical(f"{document}:{start}:{end}")


def raw_identity_matches(episode, document, start, end):
    return episode.get("id") == raw_episode_identifier(document, start, end,
        legacy=episode.get("schema") == SCHEMAS["raw_episode"][0])


def source_group_split(group, seed=17):
    value = int(canonical(["v7_natural40m_group_split_v1", seed, group]), 16) % 10000
    return "train" if value < 8000 else "val" if value < 9000 else "test"


def validation_role(group, seed=17):
    return ("soft_read_calibration" if int(canonical(["v7/val-role", seed, group])[:16], 16) % 5 == 0
            else "checkpoint_selection")
