"""Serialized, synthetic prefix-cache experiment; no model or GPU required."""
import argparse
import json
import random
from collections import OrderedDict


def replay(trace, capacity, protect_anchors=False):
    if capacity < 1:
        raise ValueError('capacity must be positive')
    cache = OrderedDict()
    total = reused = evictions = 0
    for blocks, anchor_length in trace:
        keys = [tuple(blocks[:i]) for i in range(1, len(blocks) + 1)]
        # Only a contiguous prefix can be reused. Inspect before inserting.
        hits = 0
        for key in keys:
            if key not in cache:
                break
            hits += 1
        total += len(keys)
        reused += hits
        for i, key in enumerate(keys):
            anchor = i < anchor_length
            if key in cache:
                cache.move_to_end(key)
                cache[key] = cache[key] or anchor
                continue
            if len(cache) == capacity:
                victim = next(iter(cache))
                if protect_anchors:
                    victim = next((k for k, a in cache.items() if not a), victim)
                del cache[victim]
                evictions += 1
            cache[key] = anchor
    return {'requested_blocks': total, 'reused_blocks': reused,
            'hit_rate': reused / total if total else 0.0, 'evictions': evictions}


def workload(seed, requests, agents, switch_probability):
    rng = random.Random(seed)
    agent = 0
    for request in range(requests):
        if rng.random() < switch_probability:
            agent = rng.randrange(agents)
        # Abstract equal-sized token blocks: shared system text, agent anchor,
        # then a unique variable-length request suffix.
        prefix = ['system:' + str(i) for i in range(4)]
        prefix += [f'agent:{agent}:{i}' for i in range(8)]
        suffix = [f'request:{request}:{i}' for i in range(rng.randint(4, 24))]
        yield prefix + suffix, len(prefix)


def self_test():
    assert replay([(['a', 'b'], 1)] * 2, 2)['reused_blocks'] == 2
    assert replay([(['a', 'b'], 1)] * 2, 1)['reused_blocks'] == 0
    assert replay([(['a', 'b'], 1), (['x', 'b'], 1)], 4)['reused_blocks'] == 0
    assert replay([], 1)['hit_rate'] == 0
    trace = list(workload(7, 100, 6, 0.8))
    for capacity in (16, 64):
        for policy in (False, True):
            result = replay(trace, capacity, policy)
            assert 0 <= result['reused_blocks'] <= result['requested_blocks']
            assert result == replay(trace, capacity, policy)
    print('Self-tests passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requests', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.requests < 1:
        parser.error('--requests must be positive')
    rows = []
    for switching in (0.1, 0.9):
        trace = list(workload(args.seed, args.requests, 6, switching))
        for capacity in (24, 48, 96, 192):
            for protected in (False, True):
                rows.append(dict(seed=args.seed, requests=args.requests,
                                 agents=6, switch_probability=switching,
                                 capacity_blocks=capacity,
                                 policy='anchor-first' if protected else 'lru',
                                 **replay(trace, capacity, protected)))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
