# Grouped Holdout

Create a reproducible train/test split blocked by group identifier. Useful when
multiple rows come from one document, measurement subject, batch or device.

## Usage (Python 3.10+)

    python grouped_holdout.py
    python -m unittest -v

    from grouped_holdout import grouped_holdout
    groups = ["patient-a", "patient-a", "patient-b", "patient-c"]
    train, test = grouped_holdout(groups, test_fraction=0.25, seed=42)
    assert not ({groups[i] for i in train} & {groups[i] for i in test})

Returns zero-based row indices in original order. It shuffles distinct group
IDs using a local seeded random generator and chooses the shuffled prefix
closest to the requested test-row count, preserving nonempty partitions.

## Scope

Not a stratified or chronological splitter. The requested fraction may not be
achievable with indivisible groups. The algorithm does not find an optimal
subset over all group combinations. Fit transformations on training rows only.

MIT License.
