"""Fixed relational worlds for a frozen-backbone hop feasibility pilot.

This is separate from all previous color-recall data. Answers are computed
from graph traversal. Training and evaluation share no complete world.
"""
import hashlib
import json
import random
import re

COLORS = ['red', 'blue', 'green', 'yellow']
SEEN_NAMES = ['Mira', 'Lena', 'Nora', 'Tara', 'Dora', 'Vera', 'Rosa', 'Clara']
NEW_NAMES = ['Alice', 'Bob', 'Emma', 'David', 'Helen', 'Ivan', 'Julia', 'Oscar']
QUESTIONS = {
    'train': {
        1: "What color is {name}'s key?",
        2: 'What color is the key {name} holds?',
        3: "What color is the key in {name}'s assigned locker?",
    },
    'heldout': {
        1: 'Which color does the key belonging to {name} have?',
        2: 'Which color does the key held by {name} have?',
        3: 'Which color does the key inside the locker assigned to {name} have?',
    },
}


def solve(world, name):
    if world['hop'] == 1:
        return world['person_color'][name]
    key = (world['person_key'][name] if world['hop'] == 2 else
           world['locker_key'][world['person_locker'][name]])
    return world['key_color'][key]


def world_signature(world):
    fields = ('hop', 'person_color', 'person_key', 'person_locker', 'locker_key', 'key_color')
    return json.dumps({k: world[k] for k in fields if k in world}, sort_keys=True)


def render_facts(world):
    hop = world['hop']
    facts = []
    if hop == 1:
        facts += [(f'person:{p}', f'{p} has a {c} key.') for p, c in world['person_color'].items()]
    if hop == 2:
        facts += [(f'person:{p}', f'{p} holds key {k}.') for p, k in world['person_key'].items()]
    if hop == 3:
        facts += [(f'person:{p}', f'{p} is assigned locker {l}.') for p, l in world['person_locker'].items()]
        facts += [(f'locker:{l}', f'Locker {l} contains key {k}.') for l, k in world['locker_key'].items()]
    if hop >= 2:
        facts += [(f'key:{k}', f'Key {k} is {c}.') for k, c in world['key_color'].items()]
    return facts


def required_ids(world, name):
    result = [f'person:{name}']
    if world['hop'] == 2:
        result.append('key:' + world['person_key'][name])
    if world['hop'] == 3:
        locker = world['person_locker'][name]
        result += ['locker:' + locker, 'key:' + world['locker_key'][locker]]
    return result


def build(seed=314159, train_worlds=64, eval_worlds=8):
    if train_worlds <= 0 or eval_worlds <= 0 or train_worlds % 4 or eval_worlds % 4:
        raise ValueError('world counts must be positive multiples of four for exact answer balance')
    rng = random.Random(seed)
    examples, worlds, signatures = [], {}, set()
    specs = [('train', SEEN_NAMES, 'train', train_worlds, (1, 2)),
             ('validation', SEEN_NAMES, 'train', eval_worlds, (1, 2, 3)),
             ('test_seen', SEEN_NAMES, 'train', eval_worlds, (1, 2, 3)),
             ('test_entities', NEW_NAMES, 'train', eval_worlds, (1, 2, 3)),
             ('test_templates', SEEN_NAMES, 'heldout', eval_worlds, (1, 2, 3)),
             ('test_combined', NEW_NAMES, 'heldout', eval_worlds, (1, 2, 3))]
    for split, name_pool, template, count, hops in specs:
        for hop in hops:
            built = 0
            while built < count:
                names = rng.sample(name_pool, 4)
                keys = rng.sample([f'K{i}' for i in range(1, 9)], 4)
                lockers = rng.sample([f'L{i}' for i in range(1, 9)], 4)
                colors = rng.sample(COLORS, 4)
                query_names = rng.sample(names, 2)
                quartet = []
                for rotation in range(4):
                    cs = colors[rotation:] + colors[:rotation]
                    world = {'hop': hop, 'people': names}
                    if hop == 1:
                        world['person_color'] = dict(zip(names, cs))
                    if hop == 2:
                        world['person_key'] = dict(zip(names, keys))
                    if hop == 3:
                        world['person_locker'] = dict(zip(names, lockers))
                        world['locker_key'] = dict(zip(lockers, keys))
                    if hop >= 2:
                        world['key_color'] = dict(zip(keys, cs))
                    quartet.append(world)
                if any(world_signature(w) in signatures for w in quartet):
                    continue
                for rotation, world in enumerate(quartet):
                    world_id = f'{split}-h{hop}-w{built:04d}'
                    signatures.add(world_signature(world))
                    worlds[world_id] = world
                    rendered = render_facts(world)
                    rng.shuffle(rendered)
                    fact_ids, facts = map(list, zip(*rendered))
                    for q_index, name in enumerate(query_names):
                        question = QUESTIONS[template][hop].format(name=name) + ' Answer with one color word.'
                        examples.append({
                            'id': f'{world_id}-q{q_index}', 'split': split, 'hop': hop,
                            'facts': facts, 'fact_ids': fact_ids,
                            'question': question, 'answer': solve(world, name),
                            'target': solve(world, name), 'world_id': world_id,
                            'target_entity': name, 'allowed_answers': COLORS,
                            'required_fact_indices': [fact_ids.index(k) for k in required_ids(world, name)],
                            'metadata': {'query_template': template, 'entity_pool': 'seen' if name_pool == SEEN_NAMES else 'heldout',
                                         'rotation_group': f'{split}-h{hop}-g{built//4:04d}',
                                         'rotation': rotation, 'fact_order': 'randomized',
                                         'training_hops': [1, 2]}})
                    built += 1
    data = {'schema_version': 'relational_hops_v1', 'seed': seed,
            'description': 'Independent graph worlds; one/two/three required facts; four candidate paths; exact balanced answers.',
            'training_hops': [1, 2], 'three_hop_status': 'length_extrapolation_only',
            'system_prompt': 'Use only the stated facts. Answer with one color word.',
            'worlds': worlds, 'examples': examples,
            'limits': ['Synthetic single relation family, not broad natural-language reasoning.',
                       'Held-out entities are pretrained vocabulary, not unseen tokens.',
                       'Only complete worlds are disjoint; individual relation edges may recur.',
                       'Different hops require different fact counts (4, 8, 12).',
                       'No retrieval labels or teacher outputs are training targets.']}
    validate(data)
    return data


def validate(data):
    import copy
    from collections import Counter, defaultdict
    worlds = data['worlds']
    assert worlds and data['examples'], 'dataset must contain worlds and examples'
    assert len({world_signature(w) for w in worlds.values()}) == len(worlds)
    counts, questions = defaultdict(Counter), defaultdict(Counter)
    rotations, world_examples = defaultdict(list), defaultdict(list)
    interventions = defaultdict(Counter)
    ids = set()
    for ex in data['examples']:
        assert ex['split'] in ('train', 'validation', 'test_seen', 'test_entities', 'test_templates', 'test_combined')
        if ex['split'] == 'train':
            assert ex['hop'] in data['training_hops']
        assert ex['id'] not in ids
        ids.add(ex['id'])
        world = worlds[ex['world_id']]
        name = ex['target_entity']
        assert ex['hop'] == world['hop'] and ex['hop'] in (1, 2, 3)
        assert name in world['people']
        assert solve(world, name) == ex['answer'] == ex['target']
        assert ex['allowed_answers'] == COLORS
        rendered = dict(render_facts(world))
        assert len(ex['facts']) == len(ex['fact_ids']) == 4 * ex['hop']
        assert len(set(ex['fact_ids'])) == len(ex['fact_ids'])
        assert set(ex['fact_ids']) == set(rendered), 'fact IDs do not describe this world'
        assert ex['facts'] == [rendered[k] for k in ex['fact_ids']], 'fact text differs from world'
        expected_support = [ex['fact_ids'].index(k) for k in required_ids(world, name)]
        assert ex['required_fact_indices'] == expected_support, 'required facts do not follow the query path'
        assert len(set(expected_support)) == ex['hop']
        assert not re.search(r'\b(?:red|blue|green|yellow)\b', ex['question'], flags=re.IGNORECASE)
        assert len(set(ex['facts'])) == len(ex['facts'])
        expected_template = 'heldout' if ex['split'] in ('test_templates', 'test_combined') else 'train'
        assert ex['metadata']['query_template'] == expected_template
        assert ex['question'] == QUESTIONS[expected_template][ex['hop']].format(name=name) + ' Answer with one color word.'
        counts[(ex['split'], ex['hop'])][ex['answer']] += 1
        questions[(ex['split'], ex['hop'], ex['question'])][ex['answer']] += 1
        rotations[(ex['split'], ex['hop'], ex['metadata']['rotation_group'], ex['question'])].append(ex)
        world_examples[ex['world_id']].append(ex)
        if ex['split'] in ('test_entities', 'test_combined'):
            assert set(world['people']).issubset(NEW_NAMES) and set(world['people']).isdisjoint(SEEN_NAMES)
            assert ex['metadata']['entity_pool'] == 'heldout'
        else:
            assert set(world['people']).issubset(SEEN_NAMES)
            assert ex['metadata']['entity_pool'] == 'seen'
        # Swapping the queried person's outgoing edge with another person's
        # changes the answer, without changing terminal key-color facts.
        other = next(p for p in world['people'] if p != name)
        edited = copy.deepcopy(world)
        field = {1: 'person_color', 2: 'person_key', 3: 'person_locker'}[ex['hop']]
        edited[field][name], edited[field][other] = edited[field][other], edited[field][name]
        assert solve(edited, name) != ex['answer']
        interventions[ex['hop']][0] += 1
        if ex['hop'] == 3:
            edited = copy.deepcopy(world)
            a, b = world['person_locker'][name], world['person_locker'][other]
            edited['locker_key'][a], edited['locker_key'][b] = edited['locker_key'][b], edited['locker_key'][a]
            assert solve(edited, name) != ex['answer']
            interventions[3][1] += 1
        if ex['hop'] >= 2:
            # The terminal color fact is an essential edge too. Test it rather
            # than claiming full-path sensitivity from the upstream swaps alone.
            key = (world['person_key'][name] if ex['hop'] == 2 else
                   world['locker_key'][world['person_locker'][name]])
            other_key = next(k for k, color in world['key_color'].items()
                             if k != key and color != ex['answer'])
            edited = copy.deepcopy(world)
            edited['key_color'][key], edited['key_color'][other_key] = (
                edited['key_color'][other_key], edited['key_color'][key])
            assert solve(edited, name) != ex['answer']
            interventions[ex['hop']][ex['hop']-1] += 1
    assert all(len(c) == 4 and len(set(c.values())) == 1 for c in counts.values())
    assert all(len(c) == 4 and len(set(c.values())) == 1 for c in questions.values())
    assert set(world_examples) == set(worlds), 'unreferenced world'
    assert all(len(examples) == 2 and len({e['target_entity'] for e in examples}) == 2
               and len({e['split'] for e in examples}) == 1
               for examples in world_examples.values())
    for examples in rotations.values():
        assert len(examples) == 4 and {e['metadata']['rotation'] for e in examples} == set(range(4))
        assert Counter(e['answer'] for e in examples) == Counter(COLORS), 'rotation question is not exactly balanced'
    return {'examples': len(ids), 'worlds': len(worlds),
            'groups': {f'{s}/h{h}': dict(c) for (s, h), c in counts.items()},
            'complete_world_overlap': False, 'question_only_answer_identifiability': 'exactly_balanced_per_question',
            'every_required_edge_changes_answer': True,
            'edge_intervention_counts_by_hop_and_path_position': {str(h): dict(c) for h, c in interventions.items()},
            'facts_and_required_indices_match_world': True,
            'each_question_rotation_group_has_each_color_once': True}
