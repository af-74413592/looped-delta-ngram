"""Legacy color-world generators, migrated without algorithm changes."""
import copy
import random


NAMES = ['Mira', 'Lena', 'Nora', 'Tara', 'Dora', 'Vera', 'Rosa', 'Clara']


COLORS = ['red', 'blue', 'green', 'yellow']


def dataset(seed=1729, counts=(32, 12, 24)):
    """Disjoint complete worlds; entity/color vocabulary and individual pairs may overlap."""
    rng = random.Random(seed)
    worlds, used = [], set()
    while len(worlds) < sum(counts):
        names = rng.sample(NAMES, 4)
        colors = rng.sample(COLORS, 4)
        pairs = tuple(sorted(zip(names, colors)))
        if pairs in used:
            continue
        used.add(pairs)
        rng.shuffle(names)
        mapping = dict(pairs)
        facts = [f'{name} has a {mapping[name]} key.' for name in names]
        # Two complete answers in one graph: D3 can affect the next question.
        queried = rng.sample(names, 2)
        qa = [{'question': f'What color is {name}\'s key?',
               'target': f'{name} has a {mapping[name]} key.',
               'color': mapping[name], 'entity': name} for name in queried]
        worlds.append({'id': f'world-{len(worlds):04}', 'facts': facts,
                       'questions': qa, 'world': list(pairs)})
    a, b, c = counts
    return {'train': worlds[:a], 'validation': worlds[a:a+b], 'test': worlds[a+b:a+b+c]}


def controlled_dataset(seed=1729):
    """Eight worlds, sixteen training episodes: identical questions need different colors."""
    rng = random.Random(seed)
    train, used = [], set()
    for group in range(2):
        names = NAMES[group*4:group*4+4]
        for rotation in range(4):
            mapping = {name:COLORS[(i+rotation)%4] for i,name in enumerate(names)}
            world = tuple(sorted(mapping.items()))
            used.add(world)
            for pair in range(2):
                fact_names = list(names)
                rng.shuffle(fact_names)
                queried = names[pair*2:pair*2+2]
                train.append({'id':f'fit-{group}-{rotation}-{pair}', 'world':list(world),
                              'facts':[f'{name} has a {mapping[name]} key.' for name in fact_names],
                              'questions':[{'question':f'What color is {name}\'s key?',
                                            'target':f'{name} has a {mapping[name]} key.',
                                            'color':mapping[name],'entity':name} for name in queried]})
    other = []
    while len(other) < 36:
        names = rng.sample(NAMES,4)
        mapping = dict(zip(names,rng.sample(COLORS,4)))
        world = tuple(sorted(mapping.items()))
        if world in used:
            continue
        used.add(world)
        rng.shuffle(names)
        queried = rng.sample(names,2)
        other.append({'id':f'heldout-{len(other):03}', 'world':list(world),
                      'facts':[f'{name} has a {mapping[name]} key.' for name in names],
                      'questions':[{'question':f'What color is {name}\'s key?',
                                    'target':f'{name} has a {mapping[name]} key.',
                                    'color':mapping[name],'entity':name} for name in queried]})
    return {'train':train,'validation':other[:12],'test':other[12:]}


def world_key(sample):
    return tuple(sorted(tuple(pair) for pair in sample['world']))


def expand(parent, count=32, seed=2718):
    data = copy.deepcopy(parent)
    old = {world_key(sample) for sample in data['train']}
    heldout = {world_key(sample) for split in ('validation', 'test') for sample in data[split]}
    if old & heldout or count < len(old):
        raise ValueError('invalid parent split or shrinking target')
    used = old | heldout
    rng = random.Random(seed)
    worlds = len(old)
    while worlds < count:
        names = rng.sample(NAMES, 4)
        mapping = dict(zip(names, rng.sample(COLORS, 4)))
        world = tuple(sorted(mapping.items()))
        if world in used:
            continue
        used.add(world)
        rng.shuffle(names)
        for pair in range(2):
            fact_names = names.copy()
            rng.shuffle(fact_names)
            queried = names[2*pair:2*pair+2]
            data['train'].append({
                'id': f'expanded-{worlds:04}-{pair}', 'world': list(world),
                'facts': [f'{name} has a {mapping[name]} key.' for name in fact_names],
                'questions': [{'question': f"What color is {name}'s key?",
                               'target': f'{name} has a {mapping[name]} key.',
                               'entity': name, 'color': mapping[name]} for name in queried]})
        worlds += 1
    assert data['train'][:len(parent['train'])] == parent['train']
    assert all(data[split] == parent[split] for split in ('validation', 'test'))
    assert len({world_key(sample) for sample in data['train']}) == count
    assert not ({world_key(sample) for sample in data['train']} & heldout)
    return data
