import unittest
from grouped_holdout import grouped_holdout


class GroupedHoldoutTests(unittest.TestCase):
    def test_no_group_overlap(self):
        groups = ["x", "x", "y", "z", "z", "w"]
        a, b = grouped_holdout(groups)
        self.assertFalse({groups[i] for i in a} & {groups[i] for i in b})
        self.assertEqual(sorted(a + b), list(range(6)))

    def test_reproducible(self):
        groups = list(range(20))
        self.assertEqual(grouped_holdout(groups, seed=12),
                         grouped_holdout(groups, seed=12))

    def test_exact_target_equal_groups(self):
        _, test = grouped_holdout([x for x in range(10) for _ in range(3)], .3)
        self.assertEqual(len(test), 9)

    def test_large_group_still_nonempty(self):
        a, b = grouped_holdout([1] * 99 + [2], .5)
        self.assertTrue(a)
        self.assertTrue(b)

    def test_invalid(self):
        for groups, fraction in [([], .2), ([1, 1], .2), ([1, 2], 0),
                                 ([None, 1], .2)]:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                grouped_holdout(groups, fraction)


if __name__ == "__main__":
    unittest.main()
