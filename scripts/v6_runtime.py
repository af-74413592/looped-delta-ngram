"""Shared V6 runtime: frozen 8B, random four-slot writer, bidirectional EBAP."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch.nn import functional as F

from looped_delta_ngram.memory.excess_attention import AttentionSumCapture, PRECISION_CONTRACT
from looped_delta_ngram.memory.bidirectional_attention import BidirectionalExcessAttentionPool
from looped_delta_ngram.memory.v4 import KeyFrequency, TokenNormalizer
from looped_delta_ngram.memory.v6 import V6Config, V6Memory
from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
from prepare_v6_model_manifest import file_sha, verify_model_files, TOKENIZER_FILES
from train_v4_e01 import ENCODING_PREFIX, tensor_hash, core_writer_hash
from train_v5_curriculum import CurriculumRunner, QuestionLoss
from v6_readout_contract import ARMS, question_prompt, target_text, encode_target

CAPTURE_GEOMETRY = {"layers": 36, "query_heads": 32, "kv_heads": 8}


def validate_tokenizer_verification(model, verification, manifest):
    if (verification.get("schema") != "v6_tokenizer_byte_identity_v1"
            or verification.get("status") != "passed"
            or verification.get("all_files_identical") is not True):
        raise ValueError("STOP: no successful tokenizer byte-identity verification")
    if set(verification.get("files", {})) != set(TOKENIZER_FILES):
        raise ValueError("all four tokenizer files must have been compared")
    for name in TOKENIZER_FILES:
        row = verification["files"][name]
        actual = file_sha(Path(model) / name)
        if (row.get("equal") is not True or row.get("reference_sha256") != actual
                or row.get("candidate_sha256") != actual
                or manifest["metadata"][name]["sha256"] != actual):
            raise ValueError("STOP: tokenizer bytes no longer match the reference: " + name)


class V6Runner(CurriculumRunner):
    def __init__(self, pilot, memory, *, arm, attention_capture, cache_sources=256):
        if arm not in ARMS:
            raise ValueError("V6 readout arm must be R or X")
        self.readout_arm = arm
        super().__init__(pilot, memory, cache_sources=cache_sources, pooling="excess-learned",
                         attention_capture=attention_capture, max_block_tokens=128)

    def prompt_text(self, question):
        return question_prompt(self.pilot.tokenizer, question, arm=self.readout_arm)

    def target_encoding(self, question):
        return encode_target(self.pilot.tokenizer, self.prompt_text(question["question"]),
                             target_text(question, arm=self.readout_arm), arm=self.readout_arm,
                             eos_token_id=self.pilot.eos)

    def question_loss(self, state, question, *, action_supervised=True):
        if action_supervised is not True:
            raise ValueError("V6 supervises every target token in both arms")
        encoded = self.target_encoding(question)
        prompt, target = encoded["prompt_ids"], encoded["target_ids"]
        ids = prompt + target[:-1]
        hidden, _ = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids))
        logits = self.pilot.logit(hidden[len(prompt)-1:])
        if len(logits) != len(target):
            raise RuntimeError("continuation prediction positions are misaligned")
        gold = torch.tensor(target, device=self.pilot.device)
        losses = F.cross_entropy(logits, gold, reduction="none")
        values = losses.detach().tolist()
        diagnostics = {"first_token_id": encoded["first_token_id"],
                       "first_token_text": encoded["first_token_text"], "groups": {}}
        for name, indices in (("first_token", [0]), ("format_suffix", encoded["format_suffix_indices"]),
                              ("recall_newline", encoded["recall_newline_indices"])):
            diagnostics["groups"][name] = {"tokens": len(indices),
                "loss_sum": sum(values[i] for i in indices), "supervised_tokens": len(indices)}
        continuation = target_text(question, arm=self.readout_arm)
        answer_start = len(continuation) - len(question["answer"])
        answer_indices = [i for i, (_, right) in enumerate(encoded["target_offsets"]) if right > answer_start]
        if not answer_indices:
            raise ValueError("answer-token diagnostic span is empty")
        with torch.no_grad():
            correct = (logits[answer_indices].argmax(-1) == gold[answer_indices]).tolist()
        diagnostics["answer_tokens"] = {"indices": answer_indices, "tokens": len(answer_indices),
            "loss_sum": sum(values[i] for i in answer_indices),
            "ce_nats_per_token": sum(values[i] for i in answer_indices)/len(answer_indices),
            "top1_correct": sum(correct), "top1_rate": sum(correct)/len(correct),
            "all_top1_correct": all(correct), "excludes_eos": True,
            "conditioning": "teacher-forced target prefix; R answer sees gold Recall"}
        marker_indices = sorted({0, *encoded["format_suffix_indices"], *encoded["recall_newline_indices"]})
        diagnostics["prefix_tokens"] = [{"index": i, "id": target[i],
            "text": self.pilot.tokenizer.decode([target[i]], skip_special_tokens=False),
            "span": encoded["target_offsets"][i], "ce_nats": values[i], "supervised": True}
            for i in marker_indices]
        full_loss = losses.sum()
        hits = sum(row["order"] > 0 for row in self.trace(state, prompt))
        return QuestionLoss(full_loss, full_loss, len(target), losses[:1].sum(), 1, True,
                            len(prompt), hits, diagnostics)

    def write_blocks(self, blocks):
        state = self.empty()
        self.pool_features, self.pool_diagnostics = [], []
        prefix_length = len(self.pilot.ids(ENCODING_PREFIX))
        for ids in blocks:
            hidden, embeddings = self.encode(ids, state)
            features = self.writer.excess_pool.feature_quadruples(
                hidden, self.last_attention, prefix_length=prefix_length,
                right_window=self.writer.config.right_window,
                dtype=self.writer.head_embedding.weight.dtype)
            if torch.is_grad_enabled() and features.requires_grad:
                features.retain_grad()
                self.pool_features.append(features)
            self.pool_diagnostics.append(copy.deepcopy(self.writer.excess_pool.last_stats))
            state = self.write_encoded_block(state, ids, hidden, embeddings, feature_quadruples=features)
        return state

    def write_encoded_block(self, state, ids, hidden, embeddings, *, feature_quadruples):
        """Shared QA/raw commit boundary; subclasses may add observation features."""
        return self.memory.write_block(state, ids, hidden, embeddings,
                                       feature_quadruples=feature_quadruples)


def pool_state_receipt(writer, contract):
    pool = writer.excess_pool
    baseline_sha = tensor_hash([("baseline", pool.baseline)])
    if baseline_sha != contract["baseline_tensor_sha256"]:
        raise ValueError("runtime or checkpoint changed the calibrated baseline")
    return {"core_writer_sha256": core_writer_hash(writer),
            "pool_state_sha256": tensor_hash(pool.state_dict().items()),
            "kappa_forward": float(pool.kappa_forward.detach()),
            "kappa_backward": float(pool.kappa_backward.detach()),
            "rho_forward": float(pool.rho_forward.detach()),
            "rho_backward": float(pool.rho_backward.detach())}


def build_runner(config):
    # Import lazily to keep calibration's model-only path independent of this
    # runtime and to avoid a cycle through its serialization helper.
    from calibrate_v6 import load_pool_calibration, load_cap_calibration
    model = Path(config["model"])
    manifest_path, tokenizer_path = Path(config["model_manifest"]), Path(config["tokenizer_verification"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    verify_model_files(model, manifest)
    validate_tokenizer_verification(model, verification, manifest)
    calibration = load_pool_calibration(config["pool_calibration"])
    caps = load_cap_calibration(config["cap_calibration"])
    manifest_sha, tokenizer_sha = file_sha(manifest_path), file_sha(tokenizer_path)
    pool_contract = calibration["contract"]
    cap_contract = caps.get("contract", caps)
    for name, contract in (("pool", pool_contract), ("cap", cap_contract)):
        if contract.get("model_manifest_sha256") != manifest_sha:
            raise ValueError(name + " calibration belongs to a different model manifest")
        if contract.get("tokenizer_verification_sha256") != tokenizer_sha:
            raise ValueError(name + " calibration belongs to a different tokenizer verification")
    arm = config.get("readout_arm", config.get("arm"))
    if config.get("arm", arm) != arm or arm not in ARMS:
        raise ValueError("inconsistent V6 readout arm")
    activation_checkpointing = config.get("activation_checkpointing", False)
    pilot = FrozenQwenPilot.from_pretrained(model, config.get("device", "cuda:0"),
                                            qa_checkpointing=activation_checkpointing)
    capture = None
    try:
        prefix = pilot.ids(ENCODING_PREFIX)
        if prefix != calibration["prefix_ids"]:
            raise ValueError("source prefix differs from its attention calibration")
        normalizer = TokenNormalizer(pilot.tokenizer)
        frequencies = KeyFrequency.load(config["frequencies"], normalizer)
        c_max, epsilon = caps["c_max"], caps["epsilon"]
        memory_config = V6Config(hidden_size=4096, row_dim=4096, writer_width=128,
            head_dim=32, buckets=16384, right_window=4, seed=config.get("seed", 17),
            c_max=c_max, epsilon=epsilon, idf_enabled=True)
        memory = V6Memory(memory_config, normalizer, frequencies=frequencies).to(pilot.device)
        memory.W1.requires_grad_(True)
        memory.W1.pool_score.requires_grad_(False)
        pool = BidirectionalExcessAttentionPool(calibration["baseline"].to(pilot.device),
            calibration["kappa_forward_init"], calibration["kappa_backward_init"], learnable=True)
        memory.W1.add_module("excess_pool", pool)
        capture = AttentionSumCapture(pilot.base.model, expected_layers=36,
                                      expected_query_heads=32, expected_kv_heads=8)
        runner = V6Runner(pilot, memory, arm=arm, attention_capture=capture,
                          cache_sources=config.get("cache_sources", 256))
        contract = {"schema": "v6_bidirectional_runtime_v1", "kind": "bidirectional-excess-learned",
            "capture": CAPTURE_GEOMETRY, "precision_contract": dict(PRECISION_CONTRACT),
            "pool_calibration_sha256": file_sha(config["pool_calibration"]),
            "pool_calibration_contract_sha256": calibration["contract_sha256"],
            "cap_calibration_sha256": file_sha(config["cap_calibration"]),
            "baseline_tensor_sha256": tensor_hash([("baseline", pool.baseline)]),
            "initial_pool_state_sha256": tensor_hash(pool.state_dict().items()),
            "initial_core_writer_sha256": core_writer_hash(runner.writer),
            "model_manifest_sha256": manifest_sha, "tokenizer_verification_sha256": tokenizer_sha,
            "kappa_forward_init": calibration["kappa_forward_init"],
            "kappa_backward_init": calibration["kappa_backward_init"],
            "c_max": c_max, "epsilon": epsilon, "seed": config.get("seed", 17),
            "writer_initialization": "random local CPU RNG, same seed and tensors in R and X",
            "feature_order": ["H", "right_mean_4", "excess_future", "excess_past"],
            "activation_checkpointing": activation_checkpointing,
            "injection_boundary": "before decoder layers[1] in prefill and every decode step"}
        pool_state_receipt(runner.writer, contract)
        return runner, contract
    except BaseException:
        if capture is not None:
            capture.close()
        raise
