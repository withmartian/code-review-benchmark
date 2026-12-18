"""Pipeline stage: LLM analysis of assembled PRs (3-step: suggestions, actions, matching)."""

from __future__ import annotations

import asyncio
import json
import logging
import re

from openai import BadRequestError

from config import DBConfig
from db.connection import DBAdapter
from db.repository import PRRepository
from llm.client import LLMClient
from llm.prompts import EXTRACT_BOT_SUGGESTIONS
from llm.prompts import EXTRACT_HUMAN_ACTIONS
from llm.prompts import JUDGE_MATCHING
from llm.schemas import BotSuggestionsResponse
from llm.schemas import HumanActionsResponse
from llm.schemas import MatchingResponse
from pipeline.actors import same_github_actor
from pipeline.review_coverage import comment_record_missing
from pipeline.review_coverage import completed_no_review
from pipeline.review_coverage import find_review_records
from pipeline.review_coverage import fix_code_origin
from pipeline.review_coverage import is_sonarqube_bot
from pipeline.review_coverage import is_sonarqube_quality_gate_comment
from pipeline.review_coverage import later_comment_review
from pipeline.review_coverage import notice_reasons
from pipeline.review_coverage import other_source_changes_reviewed_code
from pipeline.review_coverage import path_filtered
from pipeline.review_coverage import record_in_issue_comments
from pipeline.review_coverage import renamed_since
from pipeline.review_coverage import reviews_in_issue_comments
from pipeline.review_coverage import rewritten_review_commits
from pipeline.review_coverage import scope_config_changed
from pipeline.review_coverage import sha_index

logger = logging.getLogger(__name__)

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Embedded SonarQube Quality Gate blocks inserted into combined or consolidated summary comments.
_SONARQUBE_EMBEDDED_BLOCKS_RE = re.compile(
    r"<!--\s*sq2-sonarqube-results:(?:(?P<slot>badge|blocking|non-blocking|passing|blocking-count|footer):)?start\s*-->"
    r".*?"
    r"<!--\s*sq2-sonarqube-results:(?(slot)(?P=slot):)end\s*-->",
    re.DOTALL,
)
# Consolidated PR comment (v3): `**Quality Gate** (N)` or `**Quality Gate**` (optionally
# nested inside a `>` blockquote under "More info + options") followed by its `> ...` rows.
_SONARQUBE_CONSOLIDATED_QG_SECTION_RE = re.compile(
    r"(?m)^(?:>\s*)?\*\*Quality Gate\*\*(?: \(\d+\))?[ \t]*\n(?:(?:>\s*)?\n)*(?:>[^\n]*(?:\n|$))+",
)
_SONARQUBE_CONSOLIDATED_QG_BADGE_RE = re.compile(
    r"<a\b[^>]*>\s*<img\b[^>]*img\.shields\.io/badge/Quality_Gate-[^>]*>\s*</a>",
    re.IGNORECASE,
)


def _strip_sonarqube_static_sections(body: str) -> str:
    """Remove embedded SonarQube Quality Gate sections from a combined or consolidated summary comment."""
    text = _SONARQUBE_EMBEDDED_BLOCKS_RE.sub("", body or "")
    text = _SONARQUBE_CONSOLIDATED_QG_SECTION_RE.sub("", text)
    return _SONARQUBE_CONSOLIDATED_QG_BADGE_RE.sub("", text)


def _find_bot_review_commit(
    reviews: list[dict],
    events: list[dict],
    commits: list[dict],
    chatbot_username: str,
) -> str | None:
    """Find the commit hash the bot reviewed (hash X).

    Strategy:
    1. First review by chatbot_username in raw reviews → commit_id
    2. Fallback: original_commit_id on review_comment events in assembled timeline
    3. Last resort: last commit before bot's first comment timestamp
    """
    # Strategy 1: raw reviews
    for r in reviews:
        author = r.get("author") or r.get("user", {}).get("login", "")
        if same_github_actor(author, chatbot_username) and r.get("commit_id"):
            return r["commit_id"]

    # Strategy 2: review_comment events with original_commit_id
    for e in events:
        if e.get("event_type") == "review_comment" and same_github_actor(e.get("actor"), chatbot_username):
            data = e.get("data", {})
            if data.get("original_commit_id"):
                return data["original_commit_id"]
            if data.get("commit_id"):
                return data["commit_id"]

    # Strategy 3: last commit before bot's first comment timestamp
    is_sq = is_sonarqube_bot(chatbot_username)
    bot_first_ts = None
    for e in events:
        if same_github_actor(e.get("actor"), chatbot_username) and e.get("event_type") in (
            "review",
            "review_comment",
            "issue_comment",
        ):
            if (
                is_sq
                and e.get("event_type") == "issue_comment"
                and is_sonarqube_quality_gate_comment((e.get("data") or {}).get("body") or "")
            ):
                continue
            bot_first_ts = e.get("timestamp")
            break

    if bot_first_ts and commits:
        last_before = None
        for c in commits:
            commit_date = c.get("date") or c.get("committed_date", "")
            if commit_date and commit_date <= bot_first_ts:
                last_before = c.get("sha")
        if last_before:
            return last_before

    # Final fallback: if bot only left issue_comments (no review), use last commit
    if commits:
        return commits[-1].get("sha")

    return None


def _split_commits_at_hash(commits: list[dict], hash_x: str | None) -> tuple[list[dict], list[dict]]:
    """Split commits into pre-review (≤ hash X) and post-review (> hash X).

    Tries exact match, then SHA prefix match. If hash_x not found, all commits
    are treated as pre-review (bot saw the final state).
    """
    if not hash_x or not commits:
        return commits, []

    # Try exact match first, then prefix match
    split_idx = None
    for i, c in enumerate(commits):
        sha = c.get("sha", "")
        if sha == hash_x or sha.startswith(hash_x) or hash_x.startswith(sha):
            split_idx = i
            break

    if split_idx is None:
        logger.debug(f"commit_id {hash_x} not found in commit list, using all as pre-review")
        return commits, []

    return commits[: split_idx + 1], commits[split_idx + 1 :]


def _build_details_by_sha(commit_details: list[dict]) -> dict[str, dict]:
    """Build a lookup from SHA → commit detail (with patches)."""
    by_sha = {}
    for d in commit_details:
        sha = d.get("sha", "")
        if sha:
            by_sha[sha] = d
    return by_sha


def _format_commits_with_diffs(commits: list[dict], details_by_sha: dict[str, dict]) -> str:
    """Format commits with full patch diffs for LLM context."""
    if not commits:
        return "(no commits)"
    lines = []
    for c in commits:
        sha = c.get("sha", "")[:12]
        full_sha = c.get("sha", "")
        message = c.get("message", "")
        author = c.get("author", "unknown")
        date = c.get("date", "")
        lines.append(f"COMMIT {sha} by {author} [{date}]")
        lines.append(f"  Message: {message}")

        detail = details_by_sha.get(full_sha)
        if detail:
            files = detail.get("files", [])
            for f in files:
                filename = f.get("filename", "")
                status = f.get("status", "")
                additions = f.get("additions", 0)
                deletions = f.get("deletions", 0)
                lines.append(f"  {status.upper()} {filename} (+{additions}/-{deletions})")
                patch = f.get("patch")
                if patch:
                    lines.append(f"  ```diff\n{patch}\n  ```")
        lines.append("")
    return "\n".join(lines)


def _clean_bot_comment_body(body: str) -> str:
    """Remove hidden HTML comments that are not visible review content."""
    return _HTML_COMMENT_RE.sub("", body).strip()


def _format_bot_comments(events: list[dict], chatbot_username: str) -> str:
    """Format bot's review/review_comment/issue_comment events with full context.

    Skips review_comment replies (in_reply_to_id set) — these are responses
    to other commenters' threads, not original review suggestions.
    """
    is_sq = is_sonarqube_bot(chatbot_username)
    lines = []
    comment_num = 1
    for e in events:
        if not same_github_actor(e.get("actor"), chatbot_username):
            continue
        etype = e.get("event_type", "")
        if etype not in ("review", "review_comment", "issue_comment"):
            continue

        data = e.get("data", {})
        if etype == "review_comment" and data.get("in_reply_to_id"):
            continue

        raw_body = data.get("body") or ""
        if is_sq and etype == "issue_comment":
            if is_sonarqube_quality_gate_comment(raw_body):
                continue
            raw_body = _strip_sonarqube_static_sections(raw_body)

        ts = e.get("timestamp", "")

        if etype == "review":
            state = data.get("state", "")
            body = _clean_bot_comment_body(raw_body)
            lines.append(f"COMMENT C{comment_num} [REVIEW_BODY state={state} timestamp={ts}]")
            if body:
                lines.append(body)
        elif etype in ("review_comment", "issue_comment"):
            body = _clean_bot_comment_body(raw_body)
            path = data.get("path") or ""
            line = data.get("line") or ""
            diff_hunk = data.get("diff_hunk") or ""
            resolved = " [RESOLVED]" if data.get("is_resolved") else ""
            if etype == "review_comment":
                label = "INLINE_REVIEW_COMMENT"
                location = f" path={path}:{line}" if path else ""
            else:
                label = "ISSUE_COMMENT"
                location = ""
            lines.append(f"COMMENT C{comment_num} [{label}{location}{resolved} timestamp={ts}]")
            if diff_hunk:
                lines.append(f"Code context:\n```diff\n{diff_hunk}\n```")
            if body:
                lines.append(body)
        lines.append("")
        comment_num += 1
    return "\n".join(lines) if lines else "(no bot comments)"


def _format_post_review_activity(
    post_commits: list[dict],
    details_by_sha: dict[str, dict],
    events: list[dict],
    chatbot_username: str,
    hash_x: str | None,  # noqa: ARG001
) -> str:
    """Format post-review commits with diffs + all human comments/replies after bot review."""
    sections = []

    # Post-review commits with diffs
    if post_commits:
        sections.append("=== Post-Review Commits ===")
        sections.append(_format_commits_with_diffs(post_commits, details_by_sha))

    # Find the timestamp of hash_x to filter events after it
    # We use the bot's first comment as the cutoff for "after bot review"
    is_sq = is_sonarqube_bot(chatbot_username)
    bot_first_ts = None
    for e in events:
        if same_github_actor(e.get("actor"), chatbot_username) and e.get("event_type") in (
            "review",
            "review_comment",
            "issue_comment",
        ):
            if (
                is_sq
                and e.get("event_type") == "issue_comment"
                and is_sonarqube_quality_gate_comment((e.get("data") or {}).get("body") or "")
            ):
                continue
            bot_first_ts = e.get("timestamp")
            break

    # All human activity after bot review
    human_lines = []
    for e in events:
        if same_github_actor(e.get("actor"), chatbot_username):
            continue
        ts = e.get("timestamp", "")
        etype = e.get("event_type", "")
        if bot_first_ts and ts <= bot_first_ts:
            continue
        data = e.get("data", {})
        actor_name = e.get("actor", "unknown")

        if etype in ("review_comment", "issue_comment"):
            body = data.get("body") or ""
            path = data.get("path") or ""
            line = data.get("line") or ""
            loc = f" ({path}:{line})" if path else ""
            resolved = " [RESOLVED]" if data.get("is_resolved") else ""
            human_lines.append(f"[{ts}] {etype.upper()} by {actor_name}{loc}{resolved}:")
            if body:
                human_lines.append(f"  {body}")
        elif etype == "review":
            state = data.get("state", "")
            body = data.get("body") or ""
            human_lines.append(f"[{ts}] REVIEW by {actor_name}: {state}")
            if body:
                human_lines.append(f"  {body}")
        elif etype in ("pr_merged", "pr_closed", "pr_reopened"):
            human_lines.append(f"[{ts}] {etype.upper()} by {actor_name}")
        human_lines.append("")

    if human_lines:
        sections.append("=== Post-Review Comments & Activity ===")
        sections.append("\n".join(human_lines))

    return "\n\n".join(sections) if sections else "(no post-review activity)"


def _format_suggestions(suggestions: list[dict]) -> str:
    """Format bot suggestions for the matching prompt."""
    lines = []
    for s in suggestions:
        loc = ""
        if s.get("file_path"):
            loc = f" ({s['file_path']}"
            if s.get("line_number"):
                loc += f":{s['line_number']}"
            loc += ")"
        lines.append(f"- [{s['issue_id']}] ({s['category']}/{s['severity']}){loc}: {s['description']}")
    return "\n".join(lines) if lines else "(no suggestions)"


def _format_actions(actions: list[dict]) -> str:
    """Format human actions for the matching prompt."""
    lines = []
    for a in actions:
        loc = ""
        if a.get("file_path"):
            loc = f" ({a['file_path']})"
        lines.append(f"- [{a['action_id']}] ({a['category']}/{a['action_type']}){loc}: {a['description']}")
    return "\n".join(lines) if lines else "(no actions)"


def _with_review_commits(events: list[dict], reviews: list[dict]) -> list[dict]:
    """Timeline events with each review's commit taken from the API reviews, where the event lacks it.

    A review event from GH Archive (PullRequestReviewEvent) carries the review's id and state but
    not its commit, and assembly keeps it in place of the API review with the same id. Without the
    commit a review cannot be placed: the bot's completed reviews would read as no review at all.
    The API's commit, null included (GitHub nulls it once the reviewed commit is gone), is copied
    onto the event by review id.
    """
    by_id = {r.get("id"): r.get("commit_id") for r in reviews if r.get("id") is not None}
    out = []
    for e in events:
        data = e.get("data") or {}
        if e.get("event_type") == "review" and "commit_id" not in data and data.get("review_id") in by_id:
            e = {**e, "data": {**data, "commit_id": by_id[data["review_id"]]}}
        out.append(e)
    return out


def _deleted_bot_comments(events: list[dict], comments_read: bool, issue_comments: list[dict], chatbot_username: str) -> bool:
    """Whether the timeline holds a conversation comment of the bot that the comments read no longer
    have (deleted since). It is kept as evidence of the reviews it records, but its later edits were
    never read, so its history is incomplete."""
    if not comments_read:
        return False
    return any(
        e.get("event_type") == "issue_comment"
        and same_github_actor(e.get("actor"), chatbot_username)
        and not _read_holds(e, issue_comments)
        for e in events
    )


def _read_holds(event: dict, issue_comments: list[dict]) -> bool:
    """Whether the comments read still hold a timeline comment: by its id, or, for one without an
    id, when they hold a comment of its author with the same body or created at the same time (an
    edit keeps the creation time). Another comment of the same author (a re-posted summary, a chat
    reply) does not stand in for it: the comment is gone, and its later edits were never read."""
    data = event.get("data") or {}
    comment_id = data.get("comment_id")
    if comment_id is not None:
        return comment_id in {c.get("id") for c in issue_comments}
    return any(
        same_github_actor(c.get("author"), event.get("actor"))
        and (
            (c.get("body") or "") == (data.get("body") or "")
            or (bool(c.get("created_at")) and c.get("created_at") == event.get("timestamp"))
        )
        for c in issue_comments
    )


def _with_current_issue_comments(events: list[dict], issue_comments: list[dict] | None) -> list[dict]:
    """Timeline events with issue comments taken from the API, when they were fetched.

    The timeline holds issue comments only as GH Archive recorded them when first posted, or none
    for PRs found through the Search API. A bot that edits one status comment in place (to say a
    later push was not reviewed) says so only in the current body.

    A timeline comment the API list does not hold (``_read_holds``: deleted since, by the bot when
    it re-posted its summary or by a person hiding it) is kept: its record of a review is still
    evidence. It is kept as an earlier state of the comment (``revision_of``), since its body is the
    one first posted, not necessarily the last. Timeline comments the API list holds are replaced by
    the API's current bodies. issue_comments is None when the comments were never read; an empty
    list is a read that returned none, and every timeline comment is then one the API no longer
    holds.
    """
    if issue_comments is None:
        return events
    out = []
    for e in events:
        if e.get("event_type") != "issue_comment":
            out.append(e)
            continue
        if not _read_holds(e, issue_comments):
            # An earlier state of a comment that is gone; one without an id is marked by an empty id.
            comment_id = (e.get("data") or {}).get("comment_id")
            revision_of = comment_id if comment_id is not None else ""
            out.append({**e, "data": {**(e.get("data") or {}), "revision_of": revision_of}})
    for c in issue_comments:
        out.append(
            {
                "timestamp": c.get("created_at") or "",
                "event_type": "issue_comment",
                "actor": c.get("author") or "unknown",
                "data": {"comment_id": c.get("id"), "body": c.get("body"), "updated_at": c.get("updated_at")},
            }
        )
    out.sort(key=lambda e: e.get("timestamp") or "")
    return out


def _with_comment_revisions(events: list[dict], comment_edits: list[dict], issue_comments: list[dict]) -> list[dict]:
    """Timeline events plus the earlier revisions of edited comments, each at its edit time.

    A bot that rewrites its status comment on each push keeps only the latest state in the current
    body, so an earlier review's record, or a limit notice it later replaced, is visible only in the
    comment's edit history. Each revision becomes an issue comment posted at its edit time and marked
    revision_of. The current body, which ``issue_comments`` already holds, is normally also the
    newest revision; the one newest revision whose text is that current body is left out, and every
    other revision is kept. The match is by text, not by position: two edits with the same time can
    sort either way, and an edit whose text GitHub no longer keeps is not in the list, so the last
    revision is not always the current body.
    """
    if not comment_edits:
        return events
    current = {c.get("id"): c.get("body") for c in issue_comments}
    out = list(events)
    for c in comment_edits:
        revisions = sorted(c.get("revisions") or [], key=lambda r: r.get("edited_at") or "")
        if c.get("id") in current:
            body = current[c.get("id")]
            same = [i for i, r in enumerate(revisions) if r.get("body") == body]
            if same:
                revisions = revisions[: same[-1]] + revisions[same[-1] + 1 :]
        for r in revisions:
            out.append(
                {
                    "timestamp": r.get("edited_at") or "",
                    "event_type": "issue_comment",
                    "actor": c.get("author") or "unknown",
                    "data": {"comment_id": c.get("id"), "body": r.get("body"), "revision_of": c.get("id")},
                }
            )
    out.sort(key=lambda e: e.get("timestamp") or "")
    return out


def _exclude_unreviewed_actions(
    actions: list[dict],
    matches: list[dict],
    events: list[dict],
    commits: list[dict],
    post_commits: list[dict],
    details_by_sha: dict[str, dict],
    chatbot_username: str,
    comments_read: bool = True,
    edits_complete: bool = True,
) -> set[str]:
    """IDs of the actions left out of recall because no review of the bot read their code.

    An action is left out when every line its fix changed was written, and edited after, only in
    commits that no review of the bot covered before the fix, whatever the reason the bot did not
    review them. This holds for a matched action too: no review read that code before the fix, so
    the match comes from a review of the already-fixed code (or from outside a review) and does not
    show the bot caught the issue, just as a miss there does not show it missed one.
    The reviews come from the bot's own record of each review's range, else from its completed
    reviews and the last reviewed commit its notices name (``find_review_records``). Excluded
    actions are marked in place with excluded_from_recall (the reason) and unreviewed_commits (the
    commits that wrote or edited the lines). ``_exclude_suggestions_of_excluded_actions`` then
    leaves out of precision the suggestions whose every match is one of these actions.

    comments_read is False when the PR's conversation comments were never read (a PR enriched
    before they were, or one whose pull request was gone when they were read). For a bot that
    writes its record in those comments (``record_in_issue_comments``), its reviews cannot all be
    known then, and a review recorded only there would read as a push it never reviewed, so no
    action is left out. The same holds for a bot that posts, or may post, its reviews as conversation
    comments (``reviews_in_issue_comments``: Claude, Qodo and every bot in none of the tables).

    No action is left out either for a bot that posts its reviews as conversation comments (Claude,
    Qodo, and any bot in none of the tables: ``later_comment_review``) when it has a conversation
    comment, or a revision of one, after its first review: that review names no commit and cannot be
    placed.

    No action is left out either when the bot reviewed or named a commit that is no longer in the
    PR's commit list (``rewritten_review_commits``): after a force-push (an amend or a rebase) the
    rewritten commits cannot be matched to the reviews of the commits they replace, and would read
    as never reviewed.

    Nor when the bot writes its record in conversation comments, completed reviews on the PR, and no
    record of it is found: the comment that holds the record is gone (deleted, or never in the
    comments read), so a review that posted nothing cannot be seen, as with comments never read.

    edits_complete is False when an edit of one of the bot's comments has no text left on GitHub
    (``unavailable_edits``), or when the timeline holds a comment of the bot that the comments read
    no longer have (``_deleted_bot_comments``: its later edits were never read): a review recorded
    only in a missing revision cannot be read, so for a bot that writes its record in comments, or
    posts its reviews as comments, no action is left out.

    An unmatched action is left out too when its file is one the bot's reviews list as left out by
    the repository's path filters (``path_filtered``), and none lists as read. A matched action in
    such a file counts: that test reads which files a review listed, not when it read them, and a
    match on the file is direct evidence the bot read it.

    A PR on which the bot completed no review never gets here: ``analyze_single_pr`` skips it
    before the LLM calls (``_no_review_skip_reason``).
    """
    if not (comments_read and edits_complete) and (
        record_in_issue_comments(chatbot_username) or reviews_in_issue_comments(chatbot_username)
    ):
        return set()
    if rewritten_review_commits(events, commits, chatbot_username):
        return set()
    if later_comment_review(events, chatbot_username):
        return set()
    matched = {m.get("human_action_id") for m in matches if m.get("matched")}
    if not post_commits or not actions:
        return set()
    first = sha_index(commits, post_commits[0].get("sha"))
    if first is None:
        return set()
    records = find_review_records(events, commits, chatbot_username)
    if comment_record_missing(events, commits, chatbot_username):
        return set()
    notices = notice_reasons(events, chatbot_username)
    excluded = set()
    for a in actions:
        origin, reason, written_in = fix_code_origin(a, commits, details_by_sha, records, first - 1)
        if origin != "unreviewed":
            if a["action_id"] in matched:
                continue
            # A file the repository's path filters keep out of the bot's reviews was never read. A
            # file renamed after the first review may have been read under its old name, which the
            # stored details do not keep, so a rename keeps the fix.
            fix = sha_index(commits, (a.get("commit_sha") or "").strip())
            # A fix whose commit cannot be placed cannot be shown to change no reviewed source.
            if (
                fix is not None
                and path_filtered(a.get("file_path") or "", events, chatbot_username)
                and not renamed_since(a.get("file_path") or "", commits, details_by_sha, first, fix)
                # A filter the PR itself set, before or after the fix, may not have applied when the
                # code was reviewed: a later review's ignored list can show a filter added later.
                and not scope_config_changed(commits, details_by_sha, first, len(commits) - 1, chatbot_username)
                and other_source_changes_reviewed_code(
                    a, commits, details_by_sha, records, first - 1, events, chatbot_username
                )
                is None
            ):
                excluded.add(a["action_id"])
                a["excluded_from_recall"] = (
                    f"every review of the bot that lists {a.get('file_path')} lists it as ignored due to path filters"
                )
                a["unreviewed_commits"] = []
            continue
        excluded.add(a["action_id"])
        fix = sha_index(commits, (a.get("commit_sha") or "").strip()) or 0
        last = max((r.head for r in records if r.head < fix), default=first - 1)
        why = f"last review before the fix read {commits[max(last, first - 1)]['sha'][:12]}; {reason}"
        if notices:
            why += f"; the bot posted {', '.join(notices)} notices"
        if a["action_id"] in matched:
            why += "; a suggestion of the bot matched it"
        a["excluded_from_recall"] = why
        a["unreviewed_commits"] = list(written_in)
    return excluded


def _exclude_suggestions_of_excluded_actions(
    suggestions: list[dict], matches: list[dict], excluded_action_ids: set[str]
) -> set[str]:
    """IDs of the suggestions left out of precision: every action they matched is left out of recall.

    A suggestion matched only to fixes of code no review of the bot read before the fix
    (``_exclude_unreviewed_actions``) is neither a hit nor a miss: its match does not show the bot
    caught the issue before the fix, and it was acted on, so it is no false alarm either. It leaves
    precision, numerator and denominator. A suggestion that also matched an action still counted
    (or a match naming no action, as precision has always counted it) stays a hit; an unmatched
    suggestion stays a miss. Excluded suggestions are marked in place with excluded_from_precision.
    """
    if not excluded_action_ids:
        return set()
    hits: dict[str, set] = {}
    for m in matches:
        if m.get("matched"):
            hits.setdefault(m.get("bot_issue_id"), set()).add(m.get("human_action_id"))
    excluded = set()
    for s in suggestions:
        matched = hits.get(s["issue_id"])
        if matched and matched <= excluded_action_ids:
            excluded.add(s["issue_id"])
            s["excluded_from_precision"] = f"it matched only fixes left out of recall ({', '.join(sorted(matched))})"
    return excluded


NO_REVIEW_SKIP = "No completed review"


def _no_review_skip_reason(
    events: list[dict],
    commits: list[dict],
    chatbot_username: str,
    comments_read: bool = True,
    edits_complete: bool = True,
) -> str | None:
    """The reason to skip a PR on which the bot completed no review, else None.

    The bot completed no review when it posted notices (a rate limit, a pause, a skip) and no
    review, which GH Archive discovery admits (``completed_no_review``): no code of the PR was
    reviewed, so the PR is scored for neither precision nor recall, and ``analyze_single_pr`` skips
    it before the LLM calls, as it skips a PR with no commits. This holds even when a suggestion of
    the bot would have matched a fix (raised in a chat reply, say): with no completed review the PR
    is not scored. The reason starts with ``NO_REVIEW_SKIP`` and names the notices, so the skipped
    PRs can be counted per bot and per notice.

    This needs the whole conversation history (comments read, no edit missing), for any bot: a
    review in a comment or revision that was not read would otherwise read as none, so without it
    the PR is analysed as usual. Both are known before the LLM calls, from the stored comments and
    edits.
    """
    if not (comments_read and edits_complete) or not completed_no_review(events, commits, chatbot_username):
        return None
    notices = notice_reasons(events, chatbot_username)
    if notices:
        return f"{NO_REVIEW_SKIP} by the bot; it posted {', '.join(notices)} notices"
    return f"{NO_REVIEW_SKIP} by the bot"


async def analyze_single_pr(
    llm: LLMClient,
    repo: PRRepository,
    pr_row: dict,
    chatbot_username: str,
    model_name: str,
    beta: float = 1.0,
) -> bool:
    """Run 3-step LLM analysis on a single assembled PR. Returns True if successful."""
    assembled = pr_row.get("assembled")
    if assembled is None:
        return False

    if isinstance(assembled, str):
        assembled = json.loads(assembled)

    events = assembled.get("events", [])
    if not events:
        logger.warning(f"No events for {pr_row['repo_name']}#{pr_row['pr_number']}")
        return False

    # Parse raw columns
    def _parse_json_col(col_name: str) -> list[dict]:
        raw = pr_row.get(col_name)
        if raw is None:
            return []
        return json.loads(raw) if isinstance(raw, str) else raw

    commits = _parse_json_col("commits")
    if not commits:
        logger.warning(
            f"No commits data for {pr_row['repo_name']}#{pr_row['pr_number']} — skipping (possible repo rename/301)"
        )
        await repo.mark_skipped(pr_row["id"], "Enrichment incomplete: no commits data (possible repo rename)")
        return False

    commit_details = _parse_json_col("commit_details")
    reviews = _parse_json_col("reviews")

    # The bot's reviews and notices, current bodies and earlier revisions, read deterministically
    # (no LLM call): what the bot reviewed, for the skip below and for leaving out of recall the fixes
    # of code no review of the bot read.
    comments_read = pr_row.get("issue_comments") is not None
    issue_comments = _parse_json_col("issue_comments")
    comment_edits = _parse_json_col("issue_comment_edits")
    coverage_events = _with_comment_revisions(
        _with_current_issue_comments(_with_review_commits(events, reviews), issue_comments if comments_read else None),
        comment_edits,
        issue_comments,
    )
    edits_complete = not any(
        c.get("unavailable_edits") and same_github_actor(c.get("author"), chatbot_username) for c in comment_edits
    ) and not _deleted_bot_comments(events, comments_read, issue_comments, chatbot_username)

    # A PR on which the bot completed no review (only notices) is scored for neither metric: skipped
    # before the LLM calls, as a PR with no commits is.
    skip_reason = _no_review_skip_reason(coverage_events, commits, chatbot_username, comments_read, edits_complete)
    if skip_reason:
        logger.info(f"Skipping {pr_row['repo_name']}#{pr_row['pr_number']}: {skip_reason}")
        await repo.mark_skipped(pr_row["id"], skip_reason)
        return False

    # Find hash X (the commit the bot reviewed) and split
    hash_x = _find_bot_review_commit(reviews, events, commits, chatbot_username)
    pre_commits, post_commits = _split_commits_at_hash(commits, hash_x)
    details_by_sha = _build_details_by_sha(commit_details)

    logger.debug(
        f"{pr_row['repo_name']}#{pr_row['pr_number']}: "
        f"hash_x={hash_x and hash_x[:12]}, "
        f"pre={len(pre_commits)}, post={len(post_commits)}"
    )

    # Format inputs for LLM
    commits_under_review = _format_commits_with_diffs(pre_commits, details_by_sha)
    bot_comments = _format_bot_comments(events, chatbot_username)
    post_review_activity = _format_post_review_activity(post_commits, details_by_sha, events, chatbot_username, hash_x)

    pr_title = assembled.get("pr_title", "")
    pr_author = assembled.get("pr_author", "unknown")
    repo_name = pr_row["repo_name"]

    # Step 1: Extract bot suggestions
    prompt1 = EXTRACT_BOT_SUGGESTIONS.format(
        bot_username=chatbot_username,
        pr_title=pr_title,
        pr_author=pr_author,
        repo_name=repo_name,
        commits_under_review=commits_under_review,
        bot_comments=bot_comments,
    )
    suggestions_resp = await llm.structured_completion(prompt1, BotSuggestionsResponse)
    suggestions = [s.model_dump() for s in suggestions_resp.suggestions]

    # Step 2: Extract human actions
    prompt2 = EXTRACT_HUMAN_ACTIONS.format(
        bot_username=chatbot_username,
        pr_title=pr_title,
        pr_author=pr_author,
        repo_name=repo_name,
        post_review_commits=_format_commits_with_diffs(post_commits, details_by_sha),
        post_review_activity=post_review_activity,
    )
    actions_resp = await llm.structured_completion(prompt2, HumanActionsResponse)
    actions = [a.model_dump() for a in actions_resp.actions]

    # Step 3: Judge matching
    prompt3 = JUDGE_MATCHING.format(
        bot_username=chatbot_username,
        bot_suggestions=_format_suggestions(suggestions),
        human_actions=_format_actions(actions),
    )
    matching_resp = await llm.structured_completion(prompt3, MatchingResponse)
    matches = [m.model_dump() for m in matching_resp.matches]

    # Fixes of code no review of the bot read are left out of recall. Deterministic: the bot's own
    # record of its reviews, its reviews and notices (current bodies and earlier revisions) and the
    # stored commit patches, no LLM call. The line trace is CPU work that can take seconds on a large
    # rewrite, so it runs in a worker thread and the other PRs' LLM calls go on meanwhile.
    excluded_action_ids = await asyncio.to_thread(
        _exclude_unreviewed_actions,
        actions,
        matches,
        coverage_events,
        commits,
        post_commits,
        details_by_sha,
        chatbot_username,
        comments_read=comments_read,
        edits_complete=edits_complete,
    )

    # Suggestions whose every match is an action left out above leave precision.
    excluded_suggestion_ids = _exclude_suggestions_of_excluded_actions(suggestions, matches, excluded_action_ids)

    # Compute metrics — only count IDs that actually exist in the extracted lists
    # Recall leaves out the actions excluded above, precision the suggestions excluded above.
    suggestion_id_set = {s["issue_id"] for s in suggestions} - excluded_suggestion_ids
    action_id_set = {a["action_id"] for a in actions} - excluded_action_ids
    total_suggestions = sum(1 for s in suggestions if s["issue_id"] not in excluded_suggestion_ids)
    matched_suggestion_ids = {
        m["bot_issue_id"] for m in matches if m["matched"] and m.get("bot_issue_id") in suggestion_id_set
    }
    matched_suggestions = len(matched_suggestion_ids)
    total_actions = sum(1 for a in actions if a["action_id"] not in excluded_action_ids)
    matched_action_ids = {
        m["human_action_id"] for m in matches if m["matched"] and m.get("human_action_id") in action_id_set
    }
    matched_actions = len(matched_action_ids)

    precision = matched_suggestions / total_suggestions if total_suggestions > 0 else None
    recall = matched_actions / total_actions if total_actions > 0 else None
    f_beta = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        beta_sq = beta**2
        f_beta = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)

    # Store results
    await repo.insert_analysis(
        pr_id=pr_row["id"],
        chatbot_id=pr_row["chatbot_id"],
        bot_suggestions=suggestions,
        human_actions=actions,
        matching_results=matches,
        total_bot_comments=total_suggestions,
        matched_bot_comments=matched_suggestions,
        precision=precision,
        recall=recall,
        f_beta=f_beta,
        model_name=model_name,
    )

    logger.info(
        f"Analyzed {repo_name}#{pr_row['pr_number']}: "
        f"{total_suggestions} suggestions, {matched_suggestions} acted on, "
        f"P={precision:.2f}, R={recall:.2f}, F{beta}={f_beta:.2f}"
        if precision is not None and recall is not None and f_beta is not None
        else f"Analyzed {repo_name}#{pr_row['pr_number']}: "
        f"{total_suggestions} suggestions, {matched_suggestions} acted on"
    )
    return True


async def analyze_prs(
    cfg: DBConfig,
    db: DBAdapter,
    chatbot_id: int,
    chatbot_username: str,
    limit: int = 100,
    since: str | None = None,
    until: str | None = None,
    sort_by: str = "reviewed",
    max_per_day: int | None = None,
) -> int:
    """Run LLM analysis on all assembled, unanalyzed PRs for a chatbot.

    `since` is an inclusive lower bound on bot_reviewed_at; `until` is an exclusive
    upper bound. `sort_by` controls priority: "reviewed" (bot_reviewed_at DESC) or
    "sweep" (assembled_at DESC, for catching late-discovered PRs).
    `max_per_day` caps PRs per bot_reviewed_at date (requires `since`).
    Returns the number of PRs analyzed.
    """
    repo = PRRepository(db)
    prs = await repo.get_assembled_not_analyzed(
        chatbot_id=chatbot_id,
        limit=limit,
        since=since,
        until=until,
        sort_by=sort_by,
        max_per_day=max_per_day,
    )

    if not prs:
        logger.info(f"No unanalyzed PRs for {chatbot_username}")
        return 0

    logger.info(f"Analyzing {len(prs)} PRs for {chatbot_username}")

    llm = LLMClient(
        base_url=cfg.martian_base_url,
        api_key=cfg.martian_api_key,
        model_name=cfg.martian_model_name,
    )

    analyzed = 0
    errors = 0
    concurrency = 60
    sem = asyncio.Semaphore(concurrency)

    async def _run(pr_row: dict) -> bool:
        async with sem:
            try:
                return await analyze_single_pr(
                    llm, repo, pr_row, chatbot_username, cfg.martian_model_name, beta=cfg.f_beta
                )
            except BadRequestError as exc:
                logger.error(f"LLM 400 for {pr_row['repo_name']}#{pr_row['pr_number']}: {exc}")
                await repo.mark_error(pr_row["id"], f"LLM 400: {exc}")
                return False

    try:
        tasks = [asyncio.create_task(_run(pr_row)) for pr_row in prs]
        for coro in asyncio.as_completed(tasks):
            try:
                result = await coro
                if result:
                    analyzed += 1
            except Exception as exc:
                errors += 1
                logger.error(f"Error analyzing PR: {exc}")
            if (analyzed + errors) % 20 == 0:
                logger.info(f"Progress: {analyzed} analyzed, {errors} errors / {len(prs)} total")
    finally:
        await llm.close()

    logger.info(f"Analyzed {analyzed}/{len(prs)} PRs for {chatbot_username}")
    return analyzed
