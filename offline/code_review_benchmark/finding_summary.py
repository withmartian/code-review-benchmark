"""Summarize finding volume and severity coverage in one offline evaluation.

The comparison uses every reference in the selected evaluation files, including
older gold sets. No comments are reordered or dropped, and no scores are changed.
"""

import argparse
import json
from pathlib import Path


def _count_groups(n: int, groups: list | None) -> int:
    if type(n) is not int or n < 0:
        raise ValueError("invalid candidate count")
    # Step 2.5 skips reviews with zero or one candidate.
    if groups is None and n in (0, 1):
        return n
    if not isinstance(groups, list) or any(not isinstance(g, list) or not g for g in groups):
        raise ValueError("missing or empty deduplication groups")
    indices = [i for group in groups for i in group]
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(n)):
        raise ValueError("deduplication groups must cover each candidate exactly once")
    return len(groups)


def _coverage(keys: set[tuple[str, str, str]]) -> dict[str, int]:
    return {
        "all": len(keys),
        "high_or_critical": sum(sev in {"High", "Critical"} for _, _, sev in keys),
        "critical": sum(sev == "Critical" for _, _, sev in keys),
    }


def summarize(evaluations: dict, groups: dict, tools: list[str]) -> dict:
    """Require the same PRs and the same labeled references for all requested tools."""
    if not tools or len(tools) != len(set(tools)) or not evaluations:
        raise ValueError("provide distinct tool names and a nonempty evaluation")
    hits = {tool: set() for tool in tools}
    volumes = {tool: [] for tool in tools}
    references = set()
    for url, reviews in evaluations.items():
        expected = None
        for tool in tools:
            row = reviews.get(tool)
            if not row or row.get("skipped") or row.get("errors_count") or row.get("errors"):
                raise ValueError(f"{url} / {tool}: missing, skipped or errored evaluation")
            tp, fn = row["true_positives"], row["false_negatives"]
            if tp and not row["total_candidates"]:
                raise ValueError(f"{url} / {tool}: matches without candidates")
            if (len(tp), len(fn), len(tp) + len(fn)) != (row["tp"], row["fn"], row["total_golden"]):
                raise ValueError(f"{url} / {tool}: inconsistent reference counts")
            seen = set()
            for ref in tp + fn:
                text, severity = ref["golden_comment"], ref["severity"]
                if not text or text in seen or severity not in {"Low", "Medium", "High", "Critical"}:
                    raise ValueError(f"{url} / {tool}: duplicate, empty or unlabeled reference")
                seen.add(text)
            gold = {(url, r["golden_comment"], r["severity"]) for r in tp + fn}
            if expected is not None and gold != expected:
                raise ValueError(f"{url} / {tool}: different reference issues or severities")
            expected = gold
            references.update(gold)
            hits[tool].update((url, r["golden_comment"], r["severity"]) for r in tp)
            try:
                count = _count_groups(row["total_candidates"], groups.get(url, {}).get(tool))
            except ValueError as exc:
                raise ValueError(f"{url} / {tool}: {exc}") from exc
            volumes[tool].append(count)

    return {
        "prs": len(evaluations),
        "references": _coverage(references),
        "tools": {
            t: {
                "matched": _coverage(hits[t]),
                "finding_groups": sum(volumes[t]),
                "prs_over_two": sum(n > 2 for n in volumes[t]),
                "prs_over_five": sum(n > 5 for n in volumes[t]),
            }
            for t in tools
        },
        "matched_by_any": _coverage(set.union(*hits.values())),
        "matched_by_all": _coverage(set.intersection(*hits.values())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="One judge directory under offline/results")
    parser.add_argument("tools", nargs="+", help="Tool IDs with complete evaluations in this directory")
    args = parser.parse_args()
    try:
        evaluations = json.loads((args.directory / "evaluations.json").read_text(encoding="utf-8"))
        groups = json.loads((args.directory / "dedup_groups.json").read_text(encoding="utf-8"))
        result = summarize(evaluations, groups, args.tools)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
