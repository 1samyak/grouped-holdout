"""Group-isolated reproducible holdout splitting."""
import json
import math
import random
from collections import defaultdict


def grouped_holdout(groups, test_fraction=0.2, seed=0):
    """Return train and test row indices with no group appearing in both.

    Test size is chosen greedily at group boundaries; ties prefer the first
    shuffled prefix. Fraction is a target, not a strict row count.
    """
    ids = list(groups)
    if not math.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between zero and one")
    mapping = defaultdict(list)
    for i, group in enumerate(ids):
        if not isinstance(group, (str, int)) or isinstance(group, bool):
            raise ValueError("group identifiers must be strings or integers")
        mapping[group].append(i)
    if len(mapping) < 2:
        raise ValueError("at least two distinct groups required")
    keys = list(mapping)
    random.Random(seed).shuffle(keys)
    target = len(ids) * test_fraction
    cumulative, best_index, best_gap = 0, 1, math.inf
    for i, key in enumerate(keys[:-1], start=1):
        cumulative += len(mapping[key])
        gap = abs(cumulative - target)
        if gap < best_gap:
            best_index, best_gap = i, gap
    chosen = set(keys[:best_index])
    train = [i for i, key in enumerate(ids) if key not in chosen]
    test = [i for i, key in enumerate(ids) if key in chosen]
    return train, test


if __name__ == "__main__":
    groups = ["a", "a", "b", "b", "c", "d", "d", "d"]
    train, test = grouped_holdout(groups, test_fraction=.25, seed=42)
    print(json.dumps({"train": train, "test": test}, indent=2))
