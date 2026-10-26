"""Lossless episode normalization and legacy generic-data loading adapters."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, TypedDict

from .worlds import COLORS


class Question(TypedDict, total=False):
    """JSON-compatible question; source fields and audit annotations are retained."""

    id: str
    question: str
    target: str
    answer: str
    color: str | None
    entity: str
    allowed_answers: list[str]
    final_answer_prefix: str | None
    family: str
    output_style: str
    hop: int
    qa_index: int
    metadata: dict[str, Any]
    audit: dict[str, Any]
    source_example: dict[str, Any]
    scoring_profile: str


class Episode(TypedDict, total=False):
    """One ordered fact stream and its ordered questions, with one memory owner."""

    id: str
    episode_id: str
    world_id: str
    split: str
    episode_format: str
    facts: list[str]
    fact_targets: list[str]
    questions: list[Question]
    loss_aggregation: str
    schema_version: str
    entity_sources: dict[str, str]
    metadata: dict[str, Any]


def group_hop_examples(document, splits=None):
    """Group by explicit episode_id, with world_id fallback for the v1 draft.

    Input example order defines question order. Each episode contains its ordered
    fact stream followed by its questions; no persistent state crosses episodes.
    """
    from ..eval.scoring import normalized_answer, parse_final_answer

    examples = document.get('examples')
    if not isinstance(examples, list) or not examples:
        raise ValueError('data must contain a nonempty examples list')
    selected = set(splits) if splits is not None else None
    available = {ex.get('split') for ex in examples}
    if selected is not None and (not selected or selected - available):
        raise ValueError(f'unknown or empty split selection: {selected}')
    groups, seen = {}, set()
    for ex in examples:
        for key in ('id', 'world_id', 'split', 'question', 'answer'):
            if not isinstance(ex.get(key), str) or not ex[key].strip():
                raise ValueError(f'example requires a nonempty {key}')
        if ex['id'] in seen:
            raise ValueError(f'duplicate example id: {ex["id"]}')
        seen.add(ex['id'])
        if type(ex.get('hop')) is not int or ex['hop'] < 1:
            raise ValueError('hop must be a positive integer')
        facts = ex.get('facts')
        if (not isinstance(facts, list) or not facts or
                not all(isinstance(f, str) and f.strip() for f in facts)):
            raise ValueError('facts must be a nonempty list of nonempty strings')
        choices = ex.get('allowed_answers', COLORS)
        if (not isinstance(choices, list) or not choices
                or not all(isinstance(c, str) and c.strip() and '\n' not in c and '\r' not in c for c in choices)):
            raise ValueError('allowed_answers must contain nonempty single-line strings')
        normalized_choices = [normalized_answer(c) for c in choices]
        if (len(set(normalized_choices)) != len(choices) or '\n' in ex['answer'] or '\r' in ex['answer']
                or normalized_answer(ex['answer']) not in normalized_choices):
            raise ValueError('answer must match one unambiguous allowed answer after normalization')
        target = ex.get('target', ex['answer'])
        if not isinstance(target, str) or not target.strip():
            raise ValueError('target must be a nonempty assistant reply')
        answer_prefix = ex.get('final_answer_prefix')
        if answer_prefix is not None and (not isinstance(answer_prefix, str) or not answer_prefix.strip()
                                          or '\n' in answer_prefix or '\r' in answer_prefix):
            raise ValueError('final_answer_prefix must be a nonempty single-line string when supplied')
        if normalized_answer(target) != normalized_answer(ex['answer']) and answer_prefix is None:
            raise ValueError('multi-part targets require an explicit final_answer_prefix for scoring')
        if answer_prefix is not None and parse_final_answer(target, answer_prefix) != normalized_answer(ex['answer']):
            raise ValueError('target must have one final answer line matching answer')
        episode_id = ex.get('episode_id', ex['world_id'])
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError('episode_id must be a nonempty string when supplied')
        output_style = ex.get('output_style', 'no_copy')
        if not isinstance(output_style, str) or not output_style.strip():
            raise ValueError('output_style must be a nonempty string')
        family = ex.get('family', 'unspecified')
        if not isinstance(family, str) or not family.strip():
            raise ValueError('family must be a nonempty string')
        pair_id = ex.get('pair_id')
        if pair_id is not None and (not isinstance(pair_id, str) or not pair_id.strip()):
            raise ValueError('pair_id must be a nonempty string when supplied')
        world = groups.setdefault(episode_id, {
            'id': episode_id, 'world_id': ex['world_id'], 'split': ex['split'],
            'facts': list(facts), 'questions': [],
            'schema_version': document.get('schema_version', 'unspecified'),
        })
        if world['split'] != ex['split'] or world['facts'] != facts or world['world_id'] != ex['world_id']:
            raise ValueError('an episode must have one world, split, and ordered fact stream')
        for previous in world['questions']:
            paired = (previous['pair_id'] == pair_id if pair_id is not None and previous['pair_id'] is not None
                      else previous['question'] == ex['question'])
            if paired and previous['output_style'] != output_style:
                raise ValueError('paired output styles for the same question require independent episode_id values')
        world['questions'].append({
            'id': ex['id'], 'question': ex['question'], 'target': target,
            'answer': ex['answer'],
            'color': ex['answer'] if normalized_answer(ex['answer']) in COLORS else None,
            'hop': ex['hop'], 'allowed_answers': list(choices),
            'output_style': output_style, 'final_answer_prefix': answer_prefix,
            'pair_id': pair_id, 'family': family,
            'target_entity': ex.get('target_entity'),
            'audit': {key: ex[key] for key in
                      ('required_fact_indices', 'fact_ids', 'metadata') if key in ex},
        })
    return [world for world in groups.values()
            if selected is None or world['split'] in selected]


def load_hop_episodes(path, splits=None):
    return group_hop_examples(json.loads(Path(path).read_text(encoding='utf-8')), splits)


def normalize_episode(sample: dict[str, Any], *, split: str | None = None,
                      episode_format: str | None = None) -> Episode:
    """Add common fields without changing original strings, order, or annotations.

    This is a data adapter, not a second execution loop. A legacy color target is
    often a complete sentence, so its scoring contract remains explicitly
    different from the generic final-answer contract. Fact-only/empty streams
    remain representable for existing internal diagnostics.
    """
    from ..eval.scoring import normalized_answer

    if not isinstance(sample, dict):
        raise TypeError('episode must be a dictionary')
    result = deepcopy(sample)
    facts, questions = result.get('facts'), result.get('questions')
    if not isinstance(facts, list) or not all(isinstance(fact, str) for fact in facts):
        raise ValueError('episode facts must be a list of strings')
    if 'fact_targets' in result:
        targets = result['fact_targets']
        if (not isinstance(targets, list) or len(targets) != len(facts)
                or not all(isinstance(target, str) and target.strip() for target in targets)):
            raise ValueError('fact_targets must match facts with one nonempty string per fact')
    if result.get('loss_aggregation', 'per_turn_mean') not in ('per_turn_mean', 'balanced_turn_types'):
        raise ValueError('loss_aggregation must be per_turn_mean or balanced_turn_types')
    if not isinstance(questions, list) or not all(isinstance(question, dict) for question in questions):
        raise ValueError('episode questions must be a list of dictionaries')
    owner = result.get('episode_id', result.get('id'))
    if not isinstance(owner, str) or not owner:
        raise ValueError('episode requires id or episode_id')
    if result.get('id', owner) != owner:
        raise ValueError('id and episode_id must identify the same memory sequence')
    kind = episode_format or result.get('episode_format')
    if kind is None:
        kind = ('generic' if any(any(key in qa for key in ('answer', 'allowed_answers', 'hop', 'final_answer_prefix'))
                                 for qa in questions) else 'legacy_color')
    if kind not in ('legacy_color', 'generic'):
        raise ValueError('episode_format must be legacy_color or generic')
    if split is not None and result.get('split', split) != split:
        raise ValueError('episode split disagrees with its containing dataset split')
    result.update(id=owner, episode_id=owner, episode_format=kind)
    result.setdefault('world_id', owner)
    result.setdefault('split', split if split is not None else 'unspecified')
    result.setdefault('schema_version', 'legacy_color_v1' if kind == 'legacy_color' else 'generic_episode_v1')
    for index, qa in enumerate(questions):
        if not isinstance(qa.get('question'), str):
            raise ValueError('question text must be a string')
        qa.setdefault('target', qa.get('answer', qa.get('color')))
        if not isinstance(qa['target'], str):
            raise ValueError('question target must be a string')
        qa.setdefault('id', f'{owner}-q{index}')
        qa.setdefault('answer', qa.get('color') if qa.get('color') is not None else qa['target'])
        if not isinstance(qa['answer'], str):
            raise ValueError('question answer must be a string')
        qa.setdefault('color', qa['answer'] if normalized_answer(qa['answer']) in COLORS else None)
        qa.setdefault('allowed_answers', list(COLORS) if qa.get('color') is not None else [qa['answer']])
        qa.setdefault('final_answer_prefix', None)
        qa.setdefault('family', 'legacy_color' if kind == 'legacy_color' else 'unspecified')
        qa.setdefault('output_style', 'legacy_reply' if kind == 'legacy_color' else 'no_copy')
        qa.setdefault('audit', {})
    if kind == 'legacy_color':
        # Exactly the old loop's entity -> final fact-source registration. This
        # remains audit metadata; generic facts are never guessed this way.
        result.setdefault('entity_sources', {
            fact.split(' ', 1)[0]: f'fact-{index}' for index, fact in enumerate(facts)
        })
    return result


def normalize_document(document: dict[str, Any] | list[dict[str, Any]],
                       splits: list[str] | tuple[str, ...] | None = None) -> list[Episode]:
    """Read either legacy split dictionaries or generic example documents.

    The public legacy grouping helpers above intentionally preserve their exact
    historical output. This canonical path additionally retains raw generic
    source fields and dataset/world annotations that those helpers omitted.
    """
    if isinstance(document, list):
        episodes = [normalize_episode(sample) for sample in document]
        if splits is None:
            return episodes
        selected = set(splits)
        available = {episode['split'] for episode in episodes}
        if not selected or selected - available:
            raise ValueError('unknown or empty split selection')
        return [episode for episode in episodes if episode['split'] in selected]
    if not isinstance(document, dict):
        raise TypeError('dataset must be a dictionary or episode list')
    if 'examples' in document:
        grouped = group_hop_examples(document, splits)
        originals = {example['id']: example for example in document['examples']}
        world_records = document.get('worlds', {})
        if isinstance(world_records, list):
            world_records = {world.get('world_id', world.get('id')): world for world in world_records}
        metadata = {key: deepcopy(value) for key, value in document.items() if key not in ('examples', 'worlds')}
        episodes = []
        for group in grouped:
            for qa in group['questions']:
                original = originals[qa['id']]
                for key, value in original.items():
                    if key not in qa and key not in ('facts', 'episode_id', 'world_id', 'split'):
                        qa[key] = deepcopy(value)
                qa['source_example'] = deepcopy(original)
            group['dataset_metadata'] = deepcopy(metadata)
            if isinstance(world_records, dict) and group['world_id'] in world_records:
                group['source_world'] = deepcopy(world_records[group['world_id']])
            episodes.append(normalize_episode(group, episode_format='generic'))
        return episodes
    if 'facts' in document and 'questions' in document:
        return normalize_document([document], splits)
    available = {name for name, samples in document.items()
                 if isinstance(samples, list) and all(isinstance(sample, dict) and 'facts' in sample
                                                     and 'questions' in sample for sample in samples)}
    selected = available if splits is None else set(splits)
    if not selected or selected - available:
        raise ValueError('unknown, empty, or unsupported legacy split selection')
    return [normalize_episode(sample, split=name, episode_format='legacy_color')
            for name, samples in document.items() if name in selected for sample in samples]


def load_episodes(path: str | Path, splits=None) -> list[Episode]:
    """Load either supported dataset format into the single episode schema."""
    return normalize_document(json.loads(Path(path).read_text(encoding='utf-8')), splits)
