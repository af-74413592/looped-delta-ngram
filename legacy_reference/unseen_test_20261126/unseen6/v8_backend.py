"""Native frozen V8 clean generation and source-only row lifecycle tracing for R."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

EXPERIMENT = Path("/data/codex-v8-clean-full-20261124")
SOURCE = EXPERIMENT / "source_d3fbcc776b5c2567"
sys.path[:0] = [str(SOURCE/"scripts"), str(SOURCE/"src")]
from eval_v8_clean import load_checkpoint
from eval_v85_first_place import first_place_plan
from eval_v8_selector import support_provenance
from v7_slot_retention_trace import source_layout

CHECKPOINT_HASH = {
    "R": "bf9a6707b312047c69f13f903e0686cf08580d4b8c37535a079e5d853ead706b",
    "X": "c2179ee298cd7654b6f32d02b743693acb17e8c42d09a79b2f4aabfb32709cc5",
}


class Backend:
    def __init__(self, arm):
        run = EXPERIMENT / "runs" / (arm+"_seed17")
        checkpoint = run / "step_048322.pt"
        self.runner, _, _, receipt = load_checkpoint(run, checkpoint, device="cuda:0")
        assert receipt["readout_arm"] == arm and receipt["step"] == 48322
        assert receipt["checkpoint_sha256"] == CHECKPOINT_HASH[arm]
        self.arm = arm
        self.receipt = {**receipt, "checkpoint": str(checkpoint), "generation_mode":"greedy_search",
            "max_new_tokens":256, "greedy_check":"Every emitted token, including EOS, equals the argmax of the full native vocabulary projection."}
        self.world_id = None
        self.state = self.layout = self.histories = None

    def write_world(self, world):
        if self.world_id == world["id"]:
            return
        self.state = self.layout = self.histories = None
        runner = self.runner
        if self.arm == "R" and world["family"] == "controlled_relation_time":
            layout = source_layout(runner, world)
            histories = {}
            write = runner.write_encoded_block
            def observed(before, ids, *args, **kwargs):
                nonlocal histories
                block = before.commits["D1"]
                assert ids == layout["chunks"][block]["token_ids"]
                after = write(before, ids, *args, **kwargs)
                assert after.commits["D1"] == block+1
                next_histories = {}
                for row, key in after.row_keys.items():
                    previous = histories[row] if before.row_keys.get(row) == key else ()
                    count = after.counts[row]
                    if count == len(previous)+1:
                        previous = previous + (block,)
                    assert count == len(previous)
                    next_histories[row] = previous
                histories = next_histories
                return after
            with patch.object(runner, "write_encoded_block", observed):
                self.state = runner.write_world(world)
            self.layout, self.histories = layout, histories
        else:
            self.state = runner.write_world(world)
        self.world_id = world["id"]

    def route(self, world, question):
        if self.histories is None or question["kind"] != "memory":
            return None
        rec = dict(status="unavailable", write_count=None, writes_after=None, single_write=None)
        try:
            prefix = first_place_plan(self.runner, question)["prefix_ids"]
        except ValueError as exc:
            return {**rec, "status":"first_place_unavailable", "reason":str(exc)}
        trace, = self.runner.memory.read_trace(self.state, prefix, start=len(prefix)-1)
        if trace["row"] is None:
            return {**rec, "status":"no_active_exact_hit"}
        row, key = tuple(trace["row"]), tuple(trace["key"])
        assert self.state.row_keys[row] == key
        written = self.histories[row]
        assert len(written) == self.state.counts[row]
        rec.update(row=list(row), probe_row_key=list(key), source_block_indices=list(written))
        support = support_provenance(self.runner, world, question, self.layout)
        if support["status"] != "verified":
            return {**rec, "status":"support_unavailable", "reason":support["reason"]}
        certified = sorted(support["by_key"].get((row,key), ()))
        rec["support_key_block_indices"] = certified
        if len(certified) != 1 or certified[0] not in written:
            return {**rec, "status":"ambiguous_or_missing_support_in_current_lifetime"}
        block = certified[0]
        ordinal = written.index(block)+1
        return {**rec, "status":"measured", "write_count":len(written), "writes_after":len(written)-ordinal,
                "support_block_index":block, "support_write_ordinal":ordinal, "single_write":len(written)==1}

    @torch.no_grad()
    def generate(self, world, question):
        self.write_world(world)
        pilot = self.runner.pilot
        logit = pilot.logit
        argmax_tokens = []
        def checked_logits(last_hidden):
            logits = logit(last_hidden)
            assert logits.numel() == pilot.base.config.vocab_size
            argmax_tokens.append(int(logits.argmax()))
            return logits
        with patch.object(pilot, "logit", checked_logits):
            result = self.runner.generate_question(self.state, question["question"], limit=256)
        completed = result["completed"]
        expected = result["tokens"] + ([pilot.eos] if completed else [])
        assert argmax_tokens == expected and 1 <= len(expected) <= 256
        assert completed or len(expected)==256
        assert result["provided_action_prefix"] == "" and result["vocabulary_mask"] is False and result["memory_readonly"]
        return dict(text=result["text"], completed=completed, n_generated=result["generated_tokens"],
                    route=self.route(world,question))

    def close(self):
        self.state = self.histories = self.layout = None
        self.runner.close()


def load(arm):
    return Backend(arm)
