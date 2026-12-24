"""Tests for bot comment formatting used by LLM extraction."""

from __future__ import annotations

from pipeline.analyze import _clean_bot_comment_body
from pipeline.analyze import _format_bot_comments


def test_clean_bot_comment_body_removes_hidden_html_comments() -> None:
    body = """<!-- hidden classifier notes -->
Actual review finding.
"""

    assert _clean_bot_comment_body(body) == "Actual review finding."


def test_clean_bot_comment_body_preserves_visible_markdown_blocks() -> None:
    body = """Actual review finding.

<details>
<summary>Debug trace</summary>
Internal prompt text
</details>

<sub>generated metadata</sub>
"""

    assert _clean_bot_comment_body(body) == body.strip()


def test_clean_bot_comment_body_preserves_footer_text() -> None:
    body = """Potential null dereference here.

---
If you found this review helpful, react to this comment.
"""

    assert _clean_bot_comment_body(body) == body.strip()


def test_clean_bot_comment_body_preserves_configured_findings_after_separator() -> None:
    body = """Initial context.

---
P2: This option is configured incorrectly and can fail at runtime.
"""

    assert (
        _clean_bot_comment_body(body)
        == "Initial context.\n\n---\nP2: This option is configured incorrectly and can fail at runtime."
    )


def test_format_bot_comments_labels_and_numbers_comments() -> None:
    events = [
        {
            "actor": "reviewer[bot]",
            "event_type": "review_comment",
            "timestamp": "2026-07-01T12:00:00Z",
            "data": {
                "path": "src/app.py",
                "line": 42,
                "diff_hunk": "@@ -1 +1 @@\n-old\n+new",
                "body": "This can throw when value is null.",
            },
        },
        {
            "actor": "reviewer[bot]",
            "event_type": "review_comment",
            "timestamp": "2026-07-01T12:01:00Z",
            "data": {
                "in_reply_to_id": 123,
                "path": "src/app.py",
                "line": 42,
                "body": "Fixed now.",
            },
        },
        {
            "actor": "reviewer[bot]",
            "event_type": "review",
            "timestamp": "2026-07-01T12:02:00Z",
            "data": {"state": "commented", "body": "Summary finding."},
        },
    ]

    formatted = _format_bot_comments(events, "reviewer[bot]")

    assert "COMMENT C1 [INLINE_REVIEW_COMMENT path=src/app.py:42 timestamp=2026-07-01T12:00:00Z]" in formatted
    assert "Code context:\n```diff\n@@ -1 +1 @@\n-old\n+new\n```" in formatted
    assert "COMMENT C2 [REVIEW_BODY state=commented timestamp=2026-07-01T12:02:00Z]" in formatted
    assert "Fixed now." not in formatted


def test_format_bot_comments_ignores_sonarqube_quality_gate_comment() -> None:
    qg_body = (
        "## [![Quality Gate Failed](https://sonarsource.github.io/sonarcloud-github-static-resources"
        "/v2/checks/QualityGateBadge/qg-failed-20px.png 'Quality Gate Failed')]"
        "(https://sonarcloud.io/dashboard?id=org_repo&pullRequest=1) **Quality Gate failed**  \n"
        "Failed conditions  \n"
        "![](https://sonarsource.github.io/sonarcloud-github-static-resources/v2/common/failed-16px.png '') "
        "[15.4% Coverage on New Code](https://sonarcloud.io/component_measures?id=org_repo&pullRequest=1)  \n"
        "<!-- sqra-placement-anchor -->\n"
        "[See analysis details on SonarQube Cloud](https://sonarcloud.io/dashboard?id=org_repo&pullRequest=1)\n"
    )
    ai_summary_body = (
        "<details open>\n"
        "<summary><b>Code Review</b> <kbd>⚠️ Changes requested</kbd></summary>\n\n"
        "Null check is missing in handler.\n"
        "</details>\n"
    )
    events = [
        {
            "actor": "sonarqubecloud[bot]",
            "event_type": "issue_comment",
            "timestamp": "2026-12-17T10:00:00Z",
            "data": {"body": qg_body},
        },
        {
            "actor": "sonarqubecloud[bot]",
            "event_type": "review_comment",
            "timestamp": "2026-12-17T10:01:00Z",
            "data": {
                "path": "src/handler.ts",
                "line": 12,
                "diff_hunk": "@@ -10 +10 @@\n+foo.bar()",
                "body": "Bug: foo may be undefined here.",
            },
        },
        {
            "actor": "sonarqubecloud[bot]",
            "event_type": "issue_comment",
            "timestamp": "2026-12-17T10:01:05Z",
            "data": {"body": ai_summary_body},
        },
    ]

    formatted = _format_bot_comments(events, "sonarqubecloud[bot]")

    assert "Quality Gate failed" not in formatted
    assert "Coverage on New Code" not in formatted
    assert "COMMENT C1 [INLINE_REVIEW_COMMENT path=src/handler.ts:12 timestamp=2026-12-17T10:01:00Z]" in formatted
    assert "Bug: foo may be undefined here." in formatted
    assert "COMMENT C2 [ISSUE_COMMENT timestamp=2026-12-17T10:01:05Z]" in formatted
    assert "Null check is missing in handler." in formatted


def test_format_bot_comments_strips_embedded_sonarqube_static_blocks() -> None:
    combined_body = (
        "<!-- sq2-sonarqube-results:start -->\n"
        "Quality Gate failed: 15% coverage\n"
        "<!-- sq2-sonarqube-results:end -->\n\n"
        "<!-- sq2-sonarqube-results:blocking:start -->\n"
        "- Static analysis duplication check failed\n"
        "<!-- sq2-sonarqube-results:blocking:end -->\n"
        "AI review finding: race condition on concurrent write."
    )
    events = [
        {
            "actor": "sonarqube-cloud-us[bot]",
            "event_type": "issue_comment",
            "timestamp": "2026-12-17T10:00:00Z",
            "data": {"body": combined_body},
        }
    ]

    formatted = _format_bot_comments(events, "sonarqube-cloud-us[bot]")

    assert "Quality Gate failed" not in formatted
    assert "Static analysis duplication" not in formatted
    assert "AI review finding: race condition on concurrent write." in formatted


def test_format_bot_comments_strips_consolidated_v3_quality_gate_section() -> None:
    consolidated_body = (
        '#### <a href="https://github.com/org/repo/pull/42/files">'
        '<img src="https://img.shields.io/badge/Gitar_%C2%B7_AI_code_review-changes_requested_%C2%B7_2_open-bc4c00" '
        'alt="Gitar · AI code review: changes requested · 2 open"></a> '
        '<a href="https://sonarcloud.io/dashboard?id=org_repo&pullRequest=42">'
        '<img src="https://img.shields.io/badge/Quality_Gate-failed-cf222e?style=flat&logo=sonarqubecloud" '
        'alt="Quality Gate: failed"></a>\n\n'
        "<h3> ❌ Merge blocked </h3>\n\n"
        "**AI code review** (1)\n\n"
        "> 🚨 Security · [Auth token is logged in plain text](https://github.com/org/repo/pull/42#discussion_r1) · `auth.ts`\n\n"
        "**Quality Gate** (7)\n\n"
        "> Reliability | Medium · [Do not use Array index in keys](https://github.com/org/repo/pull/42#discussion_r2) (typescript:S6479) · `List.tsx`\n"
        "> [54.0% Coverage on New Code ↗](https://sonarcloud.io/component_measures?id=org_repo&pullRequest=42) · required ≥ 80%\n\n"
        "<details>\n"
        "<summary><b>Non-blocking fixes</b> (1)</summary>\n\n"
        "**AI code review** (1)\n\n"
        "> 💡 Performance · [Facet query refetches on every keystroke](https://github.com/org/repo/pull/42#discussion_r3) · `App.tsx`\n\n"
        "</details>\n"
    )
    events = [
        {
            "actor": "sonarqubecloud[bot]",
            "event_type": "issue_comment",
            "timestamp": "2026-12-18T10:00:00Z",
            "data": {"body": consolidated_body},
        }
    ]

    formatted = _format_bot_comments(events, "sonarqubecloud[bot]")

    assert "Auth token is logged in plain text" in formatted
    assert "Facet query refetches on every keystroke" in formatted
    assert "Do not use Array index in keys" not in formatted
    assert "54.0% Coverage on New Code" not in formatted
    assert "img.shields.io/badge/Quality_Gate-" not in formatted


def test_format_bot_comments_ignores_standalone_v3_quality_gate_comment() -> None:
    standalone_v3_qg = (
        '<a href="https://sonarcloud.io/dashboard?id=org_repo&pullRequest=42">'
        '<img src="https://img.shields.io/badge/Quality_Gate-failed-cf222e?style=flat&logo=sonarqubecloud" '
        'alt="Quality Gate: failed"></a>\n\n'
        "**Quality Gate** (2)\n\n"
        "> [54.0% Coverage on New Code ↗](https://sonarcloud.io/component_measures?id=org_repo&pullRequest=42) · required ≥ 80%\n"
    )
    events = [
        {
            "actor": "sonarqubecloud[bot]",
            "event_type": "issue_comment",
            "timestamp": "2026-12-18T10:00:00Z",
            "data": {"body": standalone_v3_qg},
        }
    ]

    assert _format_bot_comments(events, "sonarqubecloud[bot]") == "(no bot comments)"


def test_format_bot_comments_does_not_filter_other_bots() -> None:
    events = [
        {
            "actor": "other-bot[bot]",
            "event_type": "issue_comment",
            "timestamp": "2026-12-17T10:00:00Z",
            "data": {"body": "**Quality Gate failed** because of a bug in parser.py"},
        }
    ]

    formatted = _format_bot_comments(events, "other-bot[bot]")

    assert "Quality Gate failed" in formatted
