# Grouped Holdout

If one patient, document or device has several rows, a random row split may put it in both training and testing. Keep all rows with a common group ID together.

```python
from grouped_holdout import grouped_holdout

groups = ["patient-a", "patient-a", "patient-b", "patient-c"]
train, test = grouped_holdout(groups, test_fraction=0.25, seed=42)
assert not ({groups[i] for i in train} & {groups[i] for i in test})
```

The function shuffles distinct group IDs with a local seeded generator, picks the prefix closest to the requested test-row count, and returns zero-based train/test row indices in their original order. Both partitions remain nonempty.

The runnable example uses eight observations. Its target test fraction is 25%, but the selected group has one row, so the actual test set contains index 4 and the train set contains the other seven. Groups are indivisible, and the algorithm isn't a globally optimal subset solver.

```bash
python grouped_holdout.py
python -m unittest -v
```

Requires Python 3.10+. IDs must be strings or integers, with at least two distinct groups. This is not stratified or chronological splitting. Fit feature transforms on train rows only.

MIT license.
