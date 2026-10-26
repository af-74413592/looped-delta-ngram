"""Pure mixed-world generators with unchanged symbolic-oracle targets.

Dataset writing and argument parsing belong to the package CLI. Importing and
calling these generators does not write files or load model dependencies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import random
import re

FAMILIES = ('lookup', 'relation_composition', 'rule_application', 'comparison_choice', 'state_update')
SPLITS = ('train', 'validation', 'test', 'test_entities', 'test_templates')
DEFAULT_COUNTS = dict(zip(SPLITS, (32, 8, 16, 8, 8)))
COLORS = ('red', 'blue', 'green', 'yellow')
STYLES = ('answer_only', 'evidence_then_answer')
STYLE_INSTRUCTIONS = {
    'answer_only': 'Give only the final answer on one line, using the form Answer: <value>.',
    'evidence_then_answer': 'First copy only the supporting facts from the evidence, in their original input order. Then end with one line in the form Answer: <value>.',
}
READY_RULE = 'Rule: A parcel is ready for pickup exactly when it is checked and the locker containing it is open.'
TIME_RULE = "Rule: A person's current locker assignment is the assignment with the latest stated time."
FACT_COUNTS = dict(zip(FAMILIES, (4, 12, 13, 10, 17)))
EXPECTED_KINDS = {
    'lookup': ('key_color', 'key_color'),
    'relation_composition': ('assigned_key_color', 'assigned_key_color'),
    'rule_application': ('parcel_ready', 'ready_locker'),
    'comparison_choice': ('lighter_candidate', 'larger_candidate'),
    'state_update': ('current_key_color', 'previous_locker'),
}
SEEN_NAMES = ('Mira', 'Lena', 'Nora', 'Tara', 'Dora', 'Vera', 'Rosa', 'Clara')
HELD_NAMES = ('Emma', 'Anna', 'Sara', 'Maya', 'Nina', 'Lina', 'Ada', 'Eva')

# All splits use the same rule/operator vocabulary. Only test_templates uses the
# second list. Placeholder types prevent free-form question text from becoming
# an unchecked oracle program.
TEMPLATES = {
    'key_color': (
        ('What color is key {key}?', 'Give the color of key {key}.'),
        ('Which color belongs to key {key}?', 'Identify the color assigned to key {key}.')),
    'assigned_key_color': (
        ("What color is the key in {person}'s assigned locker?", 'Give the color of the key in the locker assigned to {person}.'),
        ('The locker assigned to {person} contains a key. What is its color?', "Identify the color of the key kept in {person}'s assigned locker.")),
    'parcel_ready': (
        ('Is parcel {parcel} ready for pickup?', 'Can parcel {parcel} be picked up under the rule?'),
        ('Does parcel {parcel} satisfy the pickup rule?', 'Under the stated rule, is parcel {parcel} ready to be picked up?')),
    'ready_locker': (
        ('Which of lockers {locker_a} and {locker_b} contains a parcel ready for pickup?', 'Choose the locker containing a ready parcel: {locker_a} or {locker_b}.'),
        ('A ready parcel is in one of these lockers: {locker_a}, {locker_b}. Which locker is it?', 'Identify which locker holds a pickup-ready parcel among {locker_a} and {locker_b}.')),
    'lighter_candidate': (
        ("Which of {person}'s candidate parcels has lower mass?", 'Choose the lighter parcel from the candidates for {person}.'),
        ("Among {person}'s permitted parcels, which one weighs less?", 'Identify the parcel with smaller mass within the candidate set for {person}.')),
    'larger_candidate': (
        ("Which of {person}'s candidate parcels has larger volume?", 'Choose the parcel with greater volume from the candidates for {person}.'),
        ("Among {person}'s permitted parcels, which one has more volume?", 'Identify the parcel with the greatest volume within the candidate set for {person}.')),
    'current_key_color': (
        ("What color is the key in {person}'s currently assigned locker?", 'Using the current assignment, give the color of the key for {person}.'),
        ('For the latest locker assignment of {person}, what is the color of the key inside?', 'Identify the key color for the locker currently assigned to {person}.')),
    'previous_locker': (
        ('Which locker was assigned to {person} immediately before the current assignment?', "Give the locker from {person}'s previous assignment."),
        ('Before the latest assignment of {person}, which locker was assigned?', 'Identify the locker in the assignment just before the most recent one for {person}.')),
}
PLACEHOLDERS = {'key': r'K\d+', 'person': r'[A-Z][a-z]+', 'parcel': r'P\d+',
                'locker_a': r'L\d+', 'locker_b': r'L\d+'}


def stable_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def fingerprint(value):
    return hashlib.sha256(stable_json(value).encode()).hexdigest()


def question_pattern(template):
    result = re.escape(template)
    for name, pattern in PLACEHOLDERS.items():
        result = result.replace(re.escape('{' + name + '}'), '(?P<' + name + '>' + pattern + ')')
    return re.compile(result + r'\Z')


QUESTION_PATTERNS = [(kind, bank, index, question_pattern(template))
                     for kind, banks in TEMPLATES.items() for bank, templates in enumerate(banks)
                     for index, template in enumerate(templates)]


def parse_question(core):
    for kind, bank, index, pattern in QUESTION_PATTERNS:
        match = pattern.fullmatch(core)
        if match:
            return {'kind': kind, **match.groupdict()}, bank, index
    raise ValueError('Question does not match a declared template: ' + core)


def parse_facts(facts):
    if not isinstance(facts, list) or not facts or len(facts) != len(set(facts)):
        raise ValueError('Facts must be a nonempty list of distinct sentences')
    tables = {name: {} for name in ('color', 'assignment', 'contains', 'location', 'checked',
                                    'open', 'candidates', 'mass', 'volume', 'rules')}
    tables['events'] = defaultdict(list)
    patterns = (
        ('color', r'Key (K\d+) is (red|blue|green|yellow)\.'),
        ('assignment', r'([A-Z][a-z]+) is assigned locker (L\d+)\.'),
        ('contains', r'Locker (L\d+) contains key (K\d+)\.'),
        ('location', r'Parcel (P\d+) is in locker (L\d+)\.'),
        ('checked', r'Parcel (P\d+) is (checked|not checked)\.'),
        ('open', r'Locker (L\d+) is (open|closed)\.'),
        ('candidates', r"([A-Z][a-z]+)'s candidate parcels are (P\d+) and (P\d+)\."),
        ('mass', r'Parcel (P\d+) has mass (\d+) kg\.'),
        ('volume', r'Parcel (P\d+) has volume (\d+) liters\.'),
    )
    for index, fact in enumerate(facts):
        if fact in (READY_RULE, TIME_RULE):
            tables['rules'][fact] = index
            continue
        event = re.fullmatch(r'At time (\d+), ([A-Z][a-z]+) is assigned locker (L\d+)\.', fact)
        if event:
            stamp, person, locker = event.groups()
            if any(prior[0] == int(stamp) for prior in tables['events'][person]):
                raise ValueError('Ambiguous duplicate assignment timestamp')
            tables['events'][person].append((int(stamp), locker, index))
            continue
        for table, pattern in patterns:
            match = re.fullmatch(pattern, fact)
            if not match:
                continue
            key, *values = match.groups()
            if key in tables[table]:
                raise ValueError('Duplicate or conflicting static fact: ' + table + '/' + key)
            value = tuple(values) if table == 'candidates' else values[0]
            if table in ('mass', 'volume'):
                value = int(value)
                if value <= 0:
                    raise ValueError('Measures must be positive')
            if table == 'checked':
                value = value == 'checked'
            if table == 'open':
                value = value == 'open'
            tables[table][key] = (value, index)
            break
        else:
            raise ValueError('Unknown fact sentence: ' + fact)
    for table in ('contains', 'location'):
        values = [value for value, _ in tables[table].values()]
        if len(values) != len(set(values)):
            raise ValueError('Fixture requires one-to-one ' + table + ' relations')
    return tables


def require(table, key):
    if key not in table:
        raise ValueError('Insufficient observed evidence: ' + str(key))
    return table[key]


def observed_entities(tables):
    """Reconstruct entity split membership from the actual observed prose."""
    people = set(tables['assignment']) | set(tables['candidates']) | set(tables['events'])
    keys = set(tables['color']) | {value for value, _ in tables['contains'].values()}
    lockers = (set(tables['contains']) | set(tables['open']) |
               {value for value, _ in tables['assignment'].values()} |
               {value for value, _ in tables['location'].values()} |
               {event[1] for events in tables['events'].values() for event in events})
    parcels = (set(tables['location']) | set(tables['checked']) | set(tables['mass']) |
               set(tables['volume']) | {parcel for pair, _ in tables['candidates'].values() for parcel in pair})
    return {name: sorted(values) for name, values in
            (('people', people), ('keys', keys), ('lockers', lockers), ('parcels', parcels)) if values}


def validate_family_structure(tables, family, specs):
    if tuple(spec['kind'] for spec in specs) != EXPECTED_KINDS[family]:
        raise ValueError('Question operations do not match the declared family')
    if family == 'relation_composition':
        lockers = [value for value, _ in tables['assignment'].values()]
        if len(lockers) != 4 or len(set(lockers)) != 4:
            raise ValueError('Composition assignments must be one-to-one')
    elif family == 'rule_application':
        if set(tables['rules']) != {READY_RULE} or any(len(tables[name]) != 4 for name in ('location', 'checked', 'open')):
            raise ValueError('Rule worlds require four explicit parcel/locker state records and one known rule')
    elif family == 'comparison_choice':
        first = require(tables['candidates'], specs[0]['person'])[0]
        second = require(tables['candidates'], specs[1]['person'])[0]
        if set(first) & set(second) or len(set(first + second)) != 4:
            raise ValueError('Comparison queries require disjoint candidate pairs')
        if min(tables['mass'], key=lambda key: tables['mass'][key][0]) in first:
            raise ValueError('The global lightest parcel must be an invalid distractor for Q1')
        if max(tables['volume'], key=lambda key: tables['volume'][key][0]) in second:
            raise ValueError('The global largest parcel must be an invalid distractor for Q2')
    elif family == 'state_update':
        if set(tables['rules']) != {TIME_RULE} or len(tables['events']) != 4:
            raise ValueError('Update worlds require four people and one known timestamp rule')
        for events in tables['events'].values():
            if len(events) != 2 or events[0][1] == events[1][1]:
                raise ValueError('Each person must have two different historical assignments')


def ready_with_support(tables, parcel):
    rule = require(tables['rules'], READY_RULE)
    checked = tables['checked'].get(parcel)
    if checked is not None and checked[0] is False:
        return False, {rule, checked[1]}
    location = tables['location'].get(parcel)
    opened = tables['open'].get(location[0]) if location is not None else None
    if opened is not None and opened[0] is False:
        return False, {rule, location[1], opened[1]}
    if checked is not None and checked[0] and opened is not None and opened[0]:
        return True, {rule, checked[1], location[1], opened[1]}
    raise ValueError('Readiness is not determined by the observed evidence')


def solve(facts, question_core):
    """Interpret the observed prose plus question; never read supplied labels."""
    t = parse_facts(facts)
    spec, bank, template_index = parse_question(question_core)
    kind, support = spec['kind'], set()
    if kind == 'key_color':
        answer, index = require(t['color'], spec['key']); support.add(index)
        allowed, answer_type, operations, depth = list(COLORS), 'color_word', ['lookup_key_color'], 1
    elif kind == 'assigned_key_color':
        locker, a = require(t['assignment'], spec['person'])
        key, b = require(t['contains'], locker)
        answer, c = require(t['color'], key); support.update((a, b, c))
        allowed, answer_type = list(COLORS), 'color_word'
        operations, depth = ['lookup_assignment', 'join_containment', 'lookup_key_color'], 3
    elif kind == 'parcel_ready':
        ready, support = ready_with_support(t, spec['parcel'])
        answer, allowed, answer_type = ('yes' if ready else 'no'), ['yes', 'no'], 'yes_no'
        operations, depth = ['lookup_checked', 'join_location', 'lookup_locker_open', 'apply_known_iff_rule'], 3
    elif kind == 'ready_locker':
        allowed = [spec['locker_a'], spec['locker_b']]
        if len(set(allowed)) != 2:
            raise ValueError('Ready-locker choices must be distinct')
        ready_choices = []
        for locker in allowed:
            parcels = [(p, index) for p, (place, index) in t['location'].items() if place == locker]
            if len(parcels) != 1:
                raise ValueError('Each queried locker requires exactly one observed parcel')
            parcel, index = parcels[0]
            ready, proof = ready_with_support(t, parcel)
            support.update(proof); support.add(index)
            if ready:
                ready_choices.append(locker)
        if len(ready_choices) != 1:
            raise ValueError('Ready-locker question must have exactly one answer')
        answer, answer_type = ready_choices[0], 'locker_id'
        operations, depth = ['join_location', 'evaluate_known_readiness_rule_for_both', 'select_unique_ready_locker'], 4
    elif kind in ('lighter_candidate', 'larger_candidate'):
        candidates, index = require(t['candidates'], spec['person'])
        if len(set(candidates)) != 2:
            raise ValueError('Two distinct candidates are required')
        attribute = 'mass' if kind == 'lighter_candidate' else 'volume'
        values = [require(t[attribute], candidate) for candidate in candidates]
        if values[0][0] == values[1][0]:
            raise ValueError('Comparison ties are outside this dataset')
        choice = min if attribute == 'mass' else max
        answer = choice(zip(candidates, values), key=lambda pair: pair[1][0])[0]
        support.update([index] + [record[1] for record in values])
        allowed, answer_type = list(candidates), 'parcel_id'
        operations, depth = ['lookup_candidate_set', 'lookup_' + attribute, 'argmin' if attribute == 'mass' else 'argmax'], 3
    else:
        rule = require(t['rules'], TIME_RULE)
        events = sorted(t['events'].get(spec['person'], []))
        if len(events) < (2 if kind == 'previous_locker' else 1):
            raise ValueError('Not enough observed assignment events for the requested time query')
        support.update([rule] + [event[2] for event in events])
        if kind == 'previous_locker':
            answer = events[-2][1]
            allowed = sorted({event[1] for records in t['events'].values() for event in records})
            answer_type, operations, depth = 'locker_id', ['collect_assignment_events', 'order_stated_times', 'select_previous_assignment'], 3
        elif kind == 'current_key_color':
            locker = events[-1][1]
            key, a = require(t['contains'], locker)
            answer, b = require(t['color'], key); support.update((a, b))
            allowed, answer_type = list(COLORS), 'color_word'
            operations, depth = ['collect_assignment_events', 'argmax_stated_time', 'join_containment', 'lookup_key_color'], 4
        else:
            raise ValueError('Unsupported question kind')
    return {'answer': answer, 'allowed_answers': allowed, 'answer_type': answer_type,
            'supporting_fact_indices': sorted(support), 'dependency_ops': operations,
            'dependency_depth': depth, 'query_spec': spec, 'template_bank': bank,
            'template_index': template_index, 'support_kind': 'canonical_sufficient_not_claimed_minimal'}


def balanced_pairs(count, domain, rng):
    """Latin blocks give balanced marginals and all ordered pairs per square."""
    result = []
    while len(result) < count:
        left, right = list(domain), list(domain)
        rng.shuffle(left); rng.shuffle(right)
        offsets = list(range(len(domain))); rng.shuffle(offsets)
        for offset in offsets:
            block = [(left[i], right[(i + offset) % len(domain)]) for i in range(len(domain))]
            rng.shuffle(block)
            result.extend(block)
    return result[:count]


def scheduled_pairs(family, count, training, rng):
    domain = COLORS if family in ('lookup', 'relation_composition') else tuple(range(4)) if family == 'state_update' else (0, 1)
    if not training:
        return balanced_pairs(count, domain, rng)
    queues = [iter(balanced_pairs(count // 2, domain, rng)) for _ in STYLES]
    return [next(queues[index % 2]) for index in range(count)]


def pools(entity_holdout):
    indices = range(9, 17) if entity_holdout else range(1, 9)
    return {'people': list(HELD_NAMES if entity_holdout else SEEN_NAMES),
            'keys': ['K' + str(index) for index in indices],
            'lockers': ['L' + str(index) for index in indices],
            'parcels': ['P' + str(index) for index in indices]}


def make_world(family, pair, rng, entity_holdout=False):
    pool = pools(entity_holdout)
    entities = {kind: rng.sample(values, 4) for kind, values in pool.items()}
    people, keys, lockers, parcels = (entities[kind] for kind in ('people', 'keys', 'lockers', 'parcels'))
    if family == 'lookup':
        colors = [pair[0], pair[1], rng.choice(COLORS), rng.choice(COLORS)]
        facts = [f'Key {key} is {color}.' for key, color in zip(keys, colors)]
        specs = [{'kind': 'key_color', 'key': key} for key in keys[:2]]
        entities = {'keys': keys}
    elif family == 'relation_composition':
        assigned = dict(zip(people, rng.sample(lockers, 4)))
        contained = dict(zip(lockers, rng.sample(keys, 4)))
        colors = {key: rng.choice(COLORS) for key in keys}
        for person, color in zip(people[:2], pair):
            colors[contained[assigned[person]]] = color
        facts = ([f'{person} is assigned locker {locker}.' for person, locker in assigned.items()] +
                 [f'Locker {locker} contains key {key}.' for locker, key in contained.items()] +
                 [f'Key {key} is {color}.' for key, color in colors.items()])
        specs = [{'kind': 'assigned_key_color', 'person': person} for person in people[:2]]
        entities = {'people': people, 'keys': keys, 'lockers': lockers}
    elif family == 'rule_application':
        false_states = ((False, False), (False, True), (True, False))
        states = []
        for index in range(4):
            ready = index == pair[1] if index < 2 else bool(pair[0]) if index == 2 else bool(rng.randrange(2))
            states.append((True, True) if ready else rng.choice(false_states))
        facts = [READY_RULE]
        for parcel, locker, (checked, opened) in zip(parcels, lockers, states):
            facts.extend([f'Parcel {parcel} is in locker {locker}.',
                          f'Parcel {parcel} is {"checked" if checked else "not checked"}.',
                          f'Locker {locker} is {"open" if opened else "closed"}.'])
        specs = [{'kind': 'parcel_ready', 'parcel': parcels[2]},
                 {'kind': 'ready_locker', 'locker_a': lockers[0], 'locker_b': lockers[1]}]
        entities = {'parcels': parcels, 'lockers': lockers}
    elif family == 'comparison_choice':
        mass = sorted(rng.sample(range(2, 21), 4))
        volume = sorted(rng.sample(range(2, 21), 4))
        masses = [mass[1], mass[3], mass[0], mass[2]]
        volumes = [volume[1], volume[3], volume[0], volume[2]]
        if pair[0] == 1:
            masses[0], masses[1] = masses[1], masses[0]
        if pair[1] == 0:
            volumes[2], volumes[3] = volumes[3], volumes[2]
        facts = [f"{people[0]}'s candidate parcels are {parcels[0]} and {parcels[1]}.",
                 f"{people[1]}'s candidate parcels are {parcels[2]} and {parcels[3]}."]
        facts += [f'Parcel {parcel} has mass {value} kg.' for parcel, value in zip(parcels, masses)]
        facts += [f'Parcel {parcel} has volume {value} liters.' for parcel, value in zip(parcels, volumes)]
        specs = [{'kind': 'lighter_candidate', 'person': people[0]},
                 {'kind': 'larger_candidate', 'person': people[1]}]
        entities = {'people': people[:2], 'parcels': parcels}
    elif family == 'state_update':
        old = rng.sample(lockers, 4)
        target_old = lockers[pair[1]]
        old[old.index(target_old)], old[0] = old[0], target_old
        new = list(old)
        while any(a == b for a, b in zip(old, new)):
            rng.shuffle(new)
        contained = dict(zip(lockers, rng.sample(keys, 4)))
        colors = {key: rng.choice(COLORS) for key in keys}
        colors[contained[new[0]]] = COLORS[pair[0]]
        before, after = rng.randrange(2, 13), rng.randrange(20, 36)
        facts = [TIME_RULE]
        for person, previous, current in zip(people, old, new):
            facts.extend([f'At time {before}, {person} is assigned locker {previous}.',
                          f'At time {after}, {person} is assigned locker {current}.'])
        facts += [f'Locker {locker} contains key {key}.' for locker, key in contained.items()]
        facts += [f'Key {key} is {color}.' for key, color in colors.items()]
        specs = [{'kind': 'current_key_color', 'person': people[0]},
                 {'kind': 'previous_locker', 'person': people[0]}]
        entities = {'people': people, 'keys': keys, 'lockers': lockers}
    else:
        raise ValueError('Unknown family')
    rng.shuffle(facts)
    skeleton = {'family': family, 'entities': {key: sorted(value) for key, value in entities.items()},
                'query_roles': sorted(specs, key=stable_json)}
    return facts, specs, entities, skeleton


def render_target(facts, oracle, style):
    final = 'Answer: ' + oracle['answer']
    if style == 'answer_only':
        return final
    if style != 'evidence_then_answer':
        raise ValueError('Unknown output style')
    return 'Evidence:\n' + '\n'.join(facts[index] for index in oracle['supporting_fact_indices']) + '\n' + final


def build_dataset(seed=1729, counts=None):
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    if set(counts) != set(SPLITS) or any(type(count) is not int or count <= 0 for count in counts.values()):
        raise ValueError('Provide positive integer world counts for all five splits')
    if counts['train'] % 2:
        raise ValueError('Even train worlds/family are required for exact 50/50 styles')
    worlds, examples, seen_groups, seen_worlds = [], [], set(), set()
    for split in SPLITS:
        for family in FAMILIES:
            rng = random.Random(int(fingerprint([seed, split, family])[:16], 16))
            schedule = scheduled_pairs(family, counts[split], split == 'train', rng)
            for world_index, pair in enumerate(schedule):
                for attempt in range(10000):
                    # Opaque ids are sampled independently of the answer and are
                    # never rendered into model-visible text.
                    world_id = 'world-' + f'{rng.getrandbits(128):032x}'
                    facts, specs, entities, skeleton = make_world(family, pair, rng, split == 'test_entities')
                    group = 'cf-' + fingerprint(skeleton)
                    world_hash = fingerprint(sorted(facts))
                    if group not in seen_groups and world_hash not in seen_worlds:
                        break
                else:
                    raise RuntimeError('Could not sample a new disjoint world/group')
                seen_groups.add(group); seen_worlds.add(world_hash)
                bank = int(split == 'test_templates')
                cores = [rng.choice(TEMPLATES[spec['kind']][bank]).format(**spec) for spec in specs]
                world = {'world_id': world_id, 'counterfactual_group_id': group, 'world_fingerprint': world_hash,
                         'split': split, 'family': family, 'facts': facts, 'question_cores': cores,
                         'entity_inventory': entities, 'counterfactual_skeleton': skeleton}
                worlds.append(world)
                styles = [STYLES[world_index % 2]] if split == 'train' else list(STYLES)
                for style in styles:
                    episode_id = world_id + ('-answer' if style == 'answer_only' else '-evidence')
                    for qa_index, core in enumerate(cores):
                        oracle = solve(facts, core)
                        metadata = {'family': family, 'dependency_ops': oracle['dependency_ops'],
                                    'dependency_depth': oracle['dependency_depth'],
                                    'query_kind': oracle['query_spec']['kind'],
                                    'support_kind': oracle['support_kind'],
                                    'hop_semantics': 'supporting_fact_count_not_uniform_reasoning_depth',
                                    'template_bank': 'heldout' if bank else 'seen',
                                    'template_index': oracle['template_index'],
                                    'episode_reset_policy': 'fresh memory before fact turns; no reset between QA0 and QA1',
                                    'fact_reply_protocol': 'existing Noted. + fact training targets; free uses actual generated replies'}
                        examples.append({'id': episode_id + '-q' + str(qa_index), 'episode_id': episode_id,
                                         'world_id': world_id, 'counterfactual_group_id': group,
                                         'split': split, 'family': family, 'output_style': style,
                                         'qa_index': qa_index, 'turn_index': len(facts) + qa_index, 'block_index': 0,
                                         'facts': list(facts), 'question_core': core,
                                         'question': core + '\n\n' + STYLE_INSTRUCTIONS[style],
                                         'answer': oracle['answer'], 'answer_type': oracle['answer_type'],
                                         'allowed_answers': oracle['allowed_answers'],
                                         'supporting_fact_indices': oracle['supporting_fact_indices'],
                                         'target': render_target(facts, oracle, style),
                                         'final_answer_prefix': 'Answer:',
                                         'hop': len(oracle['supporting_fact_indices']), 'metadata': metadata})
    document = {'schema_version': 'mixed_reasoning_memory_v2', 'seed': seed,
                'worlds_per_family_by_split': counts, 'family_mixture': {family: 0.2 for family in FAMILIES},
                'episode_semantics': 'Group examples by episode_id, replay its facts ONCE, then QA0 and QA1 in order in the same memory state. Paired styles have separate fresh episodes.',
                'hop_semantics': 'supporting_fact_count_not_uniform_reasoning_depth',
                'model_input_fields': ['facts', 'question'],
                'oracle_only_fields': ['answer', 'target', 'allowed_answers', 'supporting_fact_indices', 'metadata', 'world_id', 'counterfactual_group_id'],
                'fact_reply_policy': 'preserve existing Noted. + fact protocol; this dataset varies only QA output style',
                'training_objective': 'symbolic-oracle CE targets; no teacher-generated labels',
                'entity_split': {'seen_people': list(SEEN_NAMES), 'heldout_people': list(HELD_NAMES),
                                 'seen_object_suffixes': list(range(1, 9)), 'heldout_object_suffixes': list(range(9, 17))},
                'worlds': worlds, 'examples': examples}
    document['validation'] = validate_dataset(document)
    return document


def validate_dataset(document):
    worlds = document.get('worlds', [])
    examples = document.get('examples', [])
    if not worlds or not examples:
        raise ValueError('Worlds and examples must be nonempty')
    world_by_id, group_splits, fingerprint_splits = {}, {}, {}
    for world in worlds:
        if world['world_id'] in world_by_id:
            raise ValueError('Duplicate world id')
        if not re.fullmatch(r'world-[a-f0-9]{32}', world['world_id']):
            raise ValueError('World id must be opaque, not encode labels')
        world_by_id[world['world_id']] = world
        tables = parse_facts(world['facts'])
        if len(world['facts']) != FACT_COUNTS[world['family']]:
            raise ValueError('Fact count must be fixed within family')
        if fingerprint(sorted(world['facts'])) != world['world_fingerprint']:
            raise ValueError('World fact fingerprint mismatch')
        specs = [parse_question(core)[0] for core in world['question_cores']]
        actual_entities = observed_entities(tables)
        expected_skeleton = {'family': world['family'], 'entities': actual_entities,
                             'query_roles': sorted(specs, key=stable_json)}
        if world['counterfactual_skeleton'] != expected_skeleton:
            raise ValueError('Counterfactual skeleton does not match actual facts/questions')
        if 'cf-' + fingerprint(expected_skeleton) != world['counterfactual_group_id']:
            raise ValueError('Counterfactual group fingerprint mismatch')
        validate_family_structure(tables, world['family'], specs)
        if {name: sorted(values) for name, values in world['entity_inventory'].items()} != actual_entities:
            raise ValueError('Entity metadata does not match actual observed entities')
        for registry, key in ((group_splits, world['counterfactual_group_id']),
                              (fingerprint_splits, world['world_fingerprint'])):
            if key in registry and registry[key] != world['split']:
                raise ValueError('World/counterfactual group crosses splits')
            registry[key] = world['split']
        pool = pools(world['split'] == 'test_entities')
        for kind, identifiers in actual_entities.items():
            if not set(identifiers) <= set(pool[kind]):
                raise ValueError('Entity inventory violates the declared split')
        for core in world['question_cores']:
            _, bank, _ = parse_question(core)
            if bank != int(world['split'] == 'test_templates'):
                raise ValueError('Question template crosses its declared bank')
    episodes, world_episodes, seen_ids = defaultdict(list), defaultdict(set), set()
    for example in examples:
        if example['id'] in seen_ids:
            raise ValueError('Duplicate example id')
        seen_ids.add(example['id'])
        world = require(world_by_id, example['world_id'])
        for field in ('facts', 'split', 'family', 'counterfactual_group_id'):
            if example[field] != world[field]:
                raise ValueError('Example differs from its source world: ' + field)
        if example['question_core'] != world['question_cores'][example['qa_index']]:
            raise ValueError('Question differs from its source world')
        style = example['output_style']
        expected_question = example['question_core'] + '\n\n' + STYLE_INSTRUCTIONS[style]
        if example['question'] != expected_question:
            raise ValueError('Model-visible question has been altered or includes extra labels')
        oracle = solve(example['facts'], example['question_core'])
        for field in ('answer', 'answer_type', 'allowed_answers', 'supporting_fact_indices'):
            if example[field] != oracle[field]:
                raise ValueError('Symbolic oracle mismatch: ' + field)
        if example['target'] != render_target(example['facts'], oracle, style):
            raise ValueError('Target does not exactly copy support and final answer')
        if example['final_answer_prefix'] != 'Answer:' or example['hop'] != len(oracle['supporting_fact_indices']):
            raise ValueError('Final-answer or support-count contract mismatch')
        support = [example['facts'][index] for index in oracle['supporting_fact_indices']]
        if solve(support, example['question_core'])['answer'] != oracle['answer']:
            raise ValueError('Selected support is insufficient')
        if example['metadata']['dependency_ops'] != oracle['dependency_ops'] or example['metadata']['dependency_depth'] != oracle['dependency_depth']:
            raise ValueError('Dependency metadata differs from interpreter')
        if example['metadata']['family'] != example['family'] or example['metadata']['query_kind'] != oracle['query_spec']['kind']:
            raise ValueError('Family/query metadata differs from interpreter')
        episodes[example['episode_id']].append(example)
        world_episodes[example['world_id']].add(example['episode_id'])
    for episode_id, rows in episodes.items():
        if len(rows) != 2 or sorted(row['qa_index'] for row in rows) != [0, 1]:
            raise ValueError('Each independent episode must contain exactly QA0 and QA1')
        if len({(row['world_id'], row['output_style']) for row in rows}) != 1:
            raise ValueError('Episode crosses a world/style boundary')
        if rows[0]['question_core'] == rows[1]['question_core']:
            raise ValueError('The two episode questions must be distinct')
        if any(row['turn_index'] != len(row['facts']) + row['qa_index'] or row['block_index'] != 0 for row in rows):
            raise ValueError('Invalid episode turn/block ordering')
    for world_id, world in world_by_id.items():
        expected = 1 if world['split'] == 'train' else 2
        episode_ids = world_episodes[world_id]
        if len(episode_ids) != expected:
            raise ValueError('Wrong number of fresh style episodes per world')
        styles = {episodes[episode_id][0]['output_style'] for episode_id in episode_ids}
        if world['split'] != 'train' and styles != set(STYLES):
            raise ValueError('Evaluation requires independently paired styles')
    counts = Counter((world['split'], world['family']) for world in worlds)
    for split, count in document['worlds_per_family_by_split'].items():
        if any(counts[split, family] != count for family in FAMILIES):
            raise ValueError('Unequal family world counts')
    style_counts = Counter((rows[0]['split'], rows[0]['family'], rows[0]['output_style']) for rows in episodes.values())
    for split in SPLITS:
        for family in FAMILIES:
            if style_counts[split, family, STYLES[0]] != style_counts[split, family, STYLES[1]]:
                raise ValueError('Output styles must be exactly 50/50 within each family/split')
    return {'status': 'passed', 'worlds': len(worlds), 'episodes': len(episodes), 'qa_examples': len(examples),
            'world_and_counterfactual_groups_disjoint_across_splits': True,
            'answers_recomputed_from_observed_facts_and_question': True,
            'support_sets_sufficient': True, 'support_minimality_claimed': False,
            'exact_verbatim_copy_targets': True, 'two_distinct_queries_per_episode': True,
            'counts_by_split': {split: {'worlds': sum(w['split'] == split for w in worlds),
                                       'episodes': sum(rows[0]['split'] == split for rows in episodes.values()),
                                       'qa_examples': sum(e['split'] == split for e in examples)} for split in SPLITS}}
