"""Training-only counterfactual binding probe. No model or optimizer updates."""

import argparse
from contextlib import nullcontext
from copy import copy
import time

import torch

from .diagnostics import WriteMetrics
from .key_diagnostics import _event_layout, _RELATION_PHRASES, MissingEvidence
from .text import canonical_source_text, question_prompt
from .training import canonical_hash


class BindingProbe:
    def __init__(self, runner, example):
        if example.get("split") != "train" or example.get("family") != "controlled_relation_time":
            raise ValueError("binding probe requires controlled training facts")
        annotations = example["metadata"]["source_events"]
        events = []
        preferred = example["question"].get("query", {}).get("relation")
        for ev in sorted(annotations, key=lambda e: e["relation"] != preferred):
            phrase = _RELATION_PHRASES.get(ev["relation"])
            if phrase is None:
                continue
            try:
                layout = _event_layout(runner, example, ev, relation_phrase=phrase)
            except MissingEvidence:
                continue
            text = canonical_source_text(example["source_blocks"][layout["source_block_index"]])
            # Only take atomic original facts so a swap cannot leak another person's answer.
            if text.strip() != f"{layout['entity']} had {phrase} {layout['place']} in {layout['year']}.":
                continue
            events.append((layout, text))
        pair = next(
            (
                (a, b)
                for i, a in enumerate(events)
                for b in events[i + 1 :]
                if a[0]["relation"] == b[0]["relation"]
                and a[0]["year"] == b[0]["year"]
                and a[0]["entity"] != b[0]["entity"]
                and a[0]["place"] != b[0]["place"]
            ),
            None,
        )
        if pair is None:
            raise ValueError("no two distinct verified same-relation/year training facts")
        self.facts = pair
        self.names = [v["entity"] for v, _ in pair]
        self.places = [v["place"] for v, _ in pair]
        self.phrase = _RELATION_PHRASES[pair[0][0]["relation"]]
        self.year = pair[0][0]["year"]
        self.absent = next(
            n
            for n in ("Jordan Avery", "Robin Vale", "Casey Windsor")
            if all(n not in text for _, text in pair)
        )
        self.world = example.get("world_id", example.get("id"))
        self.meta = {
            "split": "train",
            "world_id": self.world,
            "absent_person": self.absent,
            "facts": [
                {
                    "source_event_id": v["source_event_id"],
                    "source_block_index": v["source_block_index"],
                    "text": text,
                    "place": v["place"],
                    "entity": v["entity"],
                    "year": v["year"],
                }
                for v, text in pair
            ],
            "construction": "two verified original training source blocks, same relation/year, unique names and distinct values; swap only place spans; third name absent from both source blocks",
        }

    def source(self, swap, reverse):
        pieces = []
        for who in range(2):
            layout, text = self.facts[who]
            left, right = layout["char_spans"]["place"]
            pieces.append((who, text[:left] + self.places[who ^ int(swap)] + text[right:]))
        return list(reversed(pieces)) if reverse else pieces

    def write(self, runner, swap, reverse):
        pieces = self.source(swap, reverse)
        blocks = [text for _, text in pieces]
        anchors = {}
        observations = {}
        for idx, (who, text) in enumerate(pieces):
            relation = self.facts[who][0]["relation"]
            event = {
                "source_block_index": idx,
                "relation": relation,
                "entity": self.names[who],
                "year": self.year,
                relation: self.places[who ^ int(swap)],
                "event_id": str(who),
            }
            layout = _event_layout(runner, {"source_blocks": blocks}, event, relation_phrase=self.phrase)
            anchors[idx] = layout

        def observe(write, idx, offset, ids):
            # Clear expired lifetimes even if budget evicted a previously untouched row.
            for row in list(observations):
                live = write.state.rows.get(row)
                if (
                    live is None
                    or live.key != observations[row][0]
                    or row in write.touched_rows
                    and live.blocks == 1
                ):
                    del observations[row]
            layout = anchors[idx]
            if offset != layout["write_chunk_token_span"][0]:
                return
            if tuple(ids) != layout["body_ids"]:
                raise ValueError("observed chunk differs from verified binding source")
            for i, e in enumerate(write.events):
                row = write.state.rows.get(e.row)
                if e.position + offset == layout["event_token_position"] and row and row.key == e.key:
                    store = observations.setdefault(e.row, (e.key, {}))[1]
                    store[pieces[idx][0]] = (
                        runner.memory.reader.project(write.targets[i]).detach().clone(),
                        write.keys[i].detach().clone(),
                    )

        state = runner.write_sources(blocks, key_observer=observe)
        conflicts = {}
        for row, (_, by_person) in observations.items():
            if set(by_person) != {0, 1}:
                continue
            (u, c), (v, d) = by_person[0], by_person[1]
            live = state.rows[row]
            conflicts[row] = {
                "row": list(row),
                "exact_key": list(live.key),
                "cap": live.cap,
                "write_value_diff_norm": float((u - v).norm()),
                "write_value_diff_over_cap": float((u - v).norm() / live.cap),
                "write_value_norms": [float(u.norm()), float(v.norm())],
                "key_cosine": torch.nn.functional.cosine_similarity(c, d, dim=-1).tolist(),
                "event_counts": live.event_counts.tolist(),
            }
        if not conflicts:
            raise ValueError("the two verified write events do not coexist in any exact row")
        return state, conflicts, anchors

    def layout(self, runner, entity):
        q = f"What was {entity}'s {self.phrase} in {self.year}?"
        tok = runner.backbone.tokenizer
        text = question_prompt(tok, q, arm=runner.readout_arm)
        header = "Answer:" if runner.readout_arm == "R" else ""
        start = text + header
        prefix = list(tok.encode(start, add_special_tokens=False))
        candidates = {}
        for label, value in zip(("A", "B", "unknown"), [*self.places, "unknown"]):
            continuation = (" " if header else "") + value
            ids = list(tok.encode(start + continuation, add_special_tokens=False))
            if ids[: len(prefix)] != prefix or len(ids) == len(prefix):
                raise ValueError("candidate does not preserve answer prefix")
            candidates[label] = ids[len(prefix) :]
        first = next((i for i, (a, b) in enumerate(zip(candidates["A"], candidates["B"])) if a != b), None)
        if first is None:
            raise ValueError("distinct candidate addresses need a divergent token")
        return q, prefix, candidates, first

    @staticmethod
    def hits(read, conflicts, upto):
        return [
            {
                "position": i,
                "row": list(row),
                "bd_ratio": read.diagnostics["bd_ratio"][i].tolist(),
                "g_w": read.diagnostics["read_gates"][i].tolist(),
            }
            for i, row in enumerate(read.rows[:upto])
            if row in conflicts
        ]

    def score(self, runner, state, conflicts, entity):
        q, prefix, candidates, first = self.layout(runner, entity)
        cell = {
            "queried_name": entity,
            "question": q,
            "prefix_sha256": canonical_hash(prefix),
            "candidate_ids": candidates,
            "first_divergence_index": first,
            "divergence_prefix_sha256": canonical_hash(prefix + candidates["A"][:first]),
        }
        signatures = {}
        for mode in ("full", "baseline_only"):
            scores = {}
            first_odds = None
            context = runner.memory.reader.baseline_only() if mode == "baseline_only" else nullcontext()
            with context:
                for label, sequence in candidates.items():
                    output, read = runner._forward(state, prefix + sequence[:-1])
                    cell["lm_head_weight_dtype"] = str(runner.backbone.base.lm_head.weight.dtype)
                    logits = runner.backbone.logits(output.hidden[len(prefix) - 1 :])
                    token_ids = torch.tensor(sequence, device=logits.device)
                    scores[label] = float(logits.log_softmax(-1).gather(1, token_ids[:, None]).sum())
                    # Query gates at the pre-injection boundary must agree across interventions.
                    sig = canonical_hash(
                        [
                            read.rows,
                            read.diagnostics["read_gates"].tolist(),
                            read.diagnostics["query_vectors"].tolist(),
                        ]
                    )
                    if mode == "full":
                        signatures[label] = sig
                    elif signatures[label] != sig:
                        raise ValueError("query vectors, gates or row IDs changed under Bd ablation")
                    if label == "A":
                        first_odds = float(
                            logits[first, candidates["A"][first]] - logits[first, candidates["B"][first]]
                        )
                        if mode == "full":
                            cell["conflict_row_hits_in_question_prefix"] = self.hits(
                                read, conflicts, len(prefix)
                            )
            cell[mode] = {
                "sequence_logp": scores,
                "A_minus_B": scores["A"] - scores["B"],
                "first_divergent_token_A_minus_B": first_odds,
                "unknown_minus_best_address": scores["unknown"] - max(scores["A"], scores["B"]),
            }
        cell["net_A_minus_B"] = cell["full"]["A_minus_B"] - cell["baseline_only"]["A_minus_B"]
        cell["net_first_divergent_A_minus_B"] = (
            cell["full"]["first_divergent_token_A_minus_B"]
            - cell["baseline_only"]["first_divergent_token_A_minus_B"]
        )
        return cell

    @torch.no_grad()
    def measure(self, runner, step, *, factorial):
        audit = copy(runner)
        audit._write_metrics = WriteMetrics(runner.memory.config.heads, runner.memory.device)
        cells = []
        awakening = None
        for swap, reverse in (
            [(s, r) for s in (False, True) for r in (False, True)] if factorial else [(False, False)]
        ):
            state, conflicts, anchors = self.write(audit, swap, reverse)
            if not swap and not reverse:
                anchor_reads = []
                question_reads = []
                for idx, (name, anchor) in enumerate(zip(self.names, (anchors[0], anchors[1]))):
                    n = anchor["event_token_position"] - anchor["write_chunk_token_span"][0] + 1
                    ids = tuple(runner.prefix_ids) + tuple(anchor["body_ids"][:n])
                    _, read = audit._forward(state, ids, address_start=len(runner.prefix_ids))
                    if read.rows[-1] not in conflicts:
                        raise ValueError("actual source anchor failed to hit its verified conflict row")
                    anchor_reads.append(
                        {
                            "entity": name,
                            "role": "source_prefix_through_pre_place_anchor",
                            "row": list(read.rows[-1]),
                            "bd_ratio": read.diagnostics["bd_ratio"][-1].tolist(),
                            "g_w": read.diagnostics["read_gates"][-1].tolist(),
                        }
                    )
                    _, prefix, _, _ = self.layout(runner, name)
                    _, natural = audit._forward(state, prefix)
                    question_reads.append(
                        {
                            "entity": name,
                            "prefix_positions": len(prefix),
                            "hits": self.hits(natural, conflicts, len(prefix)),
                        }
                    )
                awakening = {
                    "conflict_rows": list(conflicts.values()),
                    "anchor_reads": anchor_reads,
                    "question_prefix_reads": question_reads,
                }
            if factorial:
                for i, name in enumerate([*self.names, self.absent]):
                    cell = self.score(audit, state, conflicts, name)
                    matched = i < 2
                    correct = ("A", "B")[i ^ int(swap)] if matched else "unknown"
                    cell.update(
                        binding_swapped=swap,
                        write_order_reversed=reverse,
                        entity_index=i,
                        correct=correct,
                        source_sha256=canonical_hash(self.source(swap, reverse)),
                    )
                    if matched:
                        sign = 1 if correct == "A" else -1
                        for mode in ("full", "baseline_only"):
                            cell[mode]["correct_minus_decoy"] = sign * cell[mode]["A_minus_B"]
                        cell["net_correct_minus_decoy"] = sign * cell["net_A_minus_B"]
                    cells.append(cell)
        out = {"step": step, "awakening": awakening, "sampling_sha256": canonical_hash(self.meta)}
        if factorial:
            out.update(
                cells=cells,
                contrasts=binding_contrasts(cells),
                sampling=self.meta,
                score_scope="Primary: difference of candidate logits at their first divergent token, using one identical causal prefix. Secondary: whole candidate string log-probability, no EOS or length normalization. R uses forced Answer: with no Recall. X uses native direct-answer start. Absent unknown is compared to the better of the two places. LM-head scores are cast to FP32 for arithmetic. Small changes may already be rounded in BF16 logits.",
            )
        return out


def binding_contrasts(cells):
    table = {(c["binding_swapped"], c["write_order_reversed"], c["entity_index"]): c for c in cells}
    if len(table) != 12 or len(cells) != 12:
        raise ValueError("need eight binding cells and four absent controls")
    contrasts = []
    for order in (False, True):
        for i in range(3):
            a, b = (table[s, order, i] for s in (False, True))
            row = {"write_order_reversed": order, "entity_index": i}
            for metric, prefix in [
                ("net_A_minus_B", ""),
                ("net_first_divergent_A_minus_B", "first_divergent_"),
            ]:
                normal, swapped = a[metric], b[metric]
                half = (normal - swapped) / 2
                orientation = 1 if i == 0 else -1
                row[prefix + "net_A_minus_B_normal_minus_swapped_half"] = half
                row[prefix + "oriented_net_binding_gain"] = None if i == 2 else orientation * half
                row[prefix + "both_net_signs_follow_binding"] = (
                    None if i == 2 else normal * orientation > 0 and swapped * orientation < 0
                )
            contrasts.append(row)
    present = [x for x in contrasts if x["entity_index"] < 2]
    result = {"by_entity_order": contrasts}
    for prefix in ("", "first_divergent_"):
        result[prefix + "net_binding_gain"] = (
            sum(x[prefix + "oriented_net_binding_gain"] for x in present) / 4
        )
        result[prefix + "consistent_flips_out_of_four"] = sum(
            x[prefix + "both_net_signs_follow_binding"] for x in present
        )
    return result


def main(argv=None):
    from .cli import _prepared, _write_new
    from .training import build_runner
    from .checkpoint import load_checkpoint
    from .data import resolve_questions

    args = argparse.ArgumentParser(description=__doc__)
    for field in ("prepared", "checkpoint", "output"):
        args.add_argument("--" + field, required=True)
    a = args.parse_args(argv)
    config, schedule, contract = _prepared(a.prepared)
    runner = build_runner(config, restore_center=True)
    restored = load_checkpoint(a.checkpoint, runner.memory, expected_contract=contract, restore_rng=False)
    rec = schedule[0]
    sample = next(resolve_questions(rec, schedule.worlds))
    probe = BindingProbe(runner, sample)
    start = time.perf_counter()
    row = probe.measure(runner, restored["step"], factorial=True)
    row.update(
        arm=runner.readout_arm,
        checkpoint_sha256=restored["sha256"],
        checkpoint_content_sha256=restored["content_sha256"],
        seconds=time.perf_counter() - start,
    )
    _write_new(a.output, row)


if __name__ == "__main__":
    main()
