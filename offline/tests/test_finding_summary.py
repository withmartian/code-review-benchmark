"""Tests for the offline finding and coverage summary."""

from copy import deepcopy
import unittest

from code_review_benchmark.finding_summary import summarize


def _row(tp, fn, n):
    return {
        "true_positives": tp,
        "false_negatives": fn,
        "total_candidates": n,
        "tp": len(tp),
        "fn": len(fn),
        "total_golden": len(tp) + len(fn),
    }


HIGH = {"golden_comment": "Lost update", "severity": "High"}
LOW = {"golden_comment": "Extra read", "severity": "Low"}
CRITICAL = {"golden_comment": "Dropped records", "severity": "Critical"}


class TestFindingSummary(unittest.TestCase):
    def setUp(self):
        self.reviews = {
            "one": {"A": _row([HIGH, LOW], [CRITICAL], 4), "B": _row([CRITICAL, HIGH], [LOW], 2)},
            "two": {"A": _row([], [HIGH], 0), "B": _row([HIGH], [], 1)},
        }
        self.groups = {"one": {"A": [[0, 3], [1], [2]], "B": [[0], [1]]}}

    def test_shared_and_distinct_hits_across_prs(self):
        out = summarize(self.reviews, self.groups, ["A", "B"])
        self.assertEqual(out["prs"], 2)
        self.assertEqual(out["references"], {"all": 4, "high_or_critical": 3, "critical": 1})
        self.assertEqual(out["matched_by_all"], {"all": 1, "high_or_critical": 1, "critical": 0})
        self.assertEqual(out["matched_by_any"], out["references"])
        self.assertEqual(out["tools"]["A"]["matched"]["high_or_critical"], 1)
        self.assertEqual(out["tools"]["B"]["matched"]["high_or_critical"], 3)
        self.assertEqual(out["tools"]["A"]["finding_groups"], 3)
        self.assertEqual(out["tools"]["B"]["finding_groups"], 3)
        self.assertEqual(out["tools"]["A"]["prs_over_two"], 1)
        self.assertEqual(out["tools"]["B"]["prs_over_two"], 0)

    def test_thresholds_are_strict(self):
        reviews = {str(n): {"A": _row([HIGH], [], n)} for n in [2, 3, 5, 6]}
        groups = {k: {"A": [[i] for i in range(int(k))]} for k in reviews}
        out = summarize(reviews, groups, ["A"])
        self.assertEqual(out["tools"]["A"]["prs_over_two"], 3)
        self.assertEqual(out["tools"]["A"]["prs_over_five"], 1)
        self.assertEqual(out["matched_by_any"], out["matched_by_all"])

    def test_incomplete_or_invalid_groups(self):
        for groups in [None, [[0, 1]], [[0, 1], [1, 3]], [[0, 1, 2, 4]], [[0, 1, 2, 3], []]]:
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, "one / A"):
                summarize(self.reviews, {"one": {"A": groups}}, ["A"])

    def test_different_gold_with_equal_counts(self):
        for change in [{"severity": "Medium"}, {"golden_comment": "Different reference"}]:
            reviews = deepcopy(self.reviews)
            reviews["one"]["A"]["true_positives"][0] = {**HIGH, **change}
            with self.assertRaisesRegex(ValueError, "different reference"):
                summarize(reviews, self.groups, ["A", "B"])

    def test_bad_review_is_never_treated_as_silent(self):
        for change in [{"skipped": True}, {"errors_count": 1}, {"total_golden": 999}]:
            reviews = deepcopy(self.reviews)
            reviews["two"]["A"].update(change)
            with self.assertRaisesRegex(ValueError, "two / A"):
                summarize(reviews, self.groups, ["A"])
        with self.assertRaisesRegex(ValueError, "one / missing"):
            summarize(self.reviews, self.groups, ["missing"])

    def test_reject_duplicate_or_unlabeled_references(self):
        for refs in [[LOW, LOW], [{"golden_comment": "Unknown", "severity": None}]]:
            with self.assertRaisesRegex(ValueError, "reference"):
                summarize({"one": {"A": _row(refs, [], 1)}}, {}, ["A"])

    def test_reject_invalid_candidate_counts_and_phantom_matches(self):
        for n in [-1, 1.5, 0]:
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "candidate"):
                summarize({"one": {"A": _row([HIGH], [], n)}}, {}, ["A"])

    def test_one_finding_can_match_two_references(self):
        out = summarize({"one": {"A": _row([HIGH, CRITICAL], [], 1)}}, {}, ["A"])
        self.assertEqual(out["tools"]["A"]["matched"]["all"], 2)
        self.assertEqual(out["tools"]["A"]["finding_groups"], 1)
