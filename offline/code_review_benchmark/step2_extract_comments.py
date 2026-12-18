#!/usr/bin/env python3
"""
Extract candidate code review comments from tool reviews.

Uses LLM to extract individual issues from all review comments.

Candidates are stored per-model in results/{model}/candidates.json.
"""

import asyncio
import json
import os
from pathlib import Path
import re

from openai import AsyncOpenAI

RESULTS_DIR = Path("results")
BENCHMARK_DATA_FILE = RESULTS_DIR / "benchmark_data.json"
BATCH_SIZE = 50

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


EXTRACT_PROMPT = """You are analyzing an AI code review to extract individual issues mentioned.

Each comment block is labeled as `[INLINE path:line]` (a review comment on a
specific file/line) or `[SUMMARY]` (a top-level review body or PR comment).

The review may contain multiple comments or discuss multiple distinct problems.
Extract each separate issue as a standalone item.

Code Review Comments:
{comment}

Instructions:
- Extract each distinct code issue, bug, or concern mentioned
- Include the relevant file path or symbol name when known from the comment header or body
- Each issue should be a single, specific problem (not a general observation)
- Deduplicate issues repeated across `[INLINE ...]` comments and `[SUMMARY]`
  overview tables or agent-prompt blocks (extract each underlying issue once)
- Ignore meta-commentary like "I found 2 issues", progress/status banners
  (e.g. "running a review now"), high-level PR risk/impact summaries or
  walkthroughs without a concrete defect, and "prompt for AI agents" scaffolding
- Ignore sign-offs, greetings, or formatting instructions
- If the comments contain no actionable code review issues, return an empty list

Example input:
"[INLINE src/users.py:42]
Found several problems: 1) The getUserById function doesn't handle null input, which will cause a crash.
2) The cache key uses user.name but should use user.id for uniqueness.
Also, consider adding retry logic for the API call."

Example output:
{{"issues": [
  "src/users.py: getUserById function doesn't handle null input, causing potential crash",
  "src/users.py: Cache key uses user.name instead of user.id, breaking uniqueness",
  "src/users.py: Missing retry logic for API call"
]}}

Respond with ONLY a JSON object:
{{"issues": ["issue 1", "issue 2", ...]}}"""


def load_dotenv():
    """Load .env file into environment."""
    env_path = Path(".env")
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def sanitize_model_name(model: str) -> str:
    """Sanitize model name for use as directory name."""
    return model.strip().replace("/", "_")


def get_model_dir() -> Path:
    """Get the model-specific results directory, creating it if needed."""
    model = os.environ.get("MARTIAN_MODEL", "openai/gpt-4o-mini")
    model_dir = RESULTS_DIR / sanitize_model_name(model)
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


class CandidateExtractor:
    def __init__(self):
        load_dotenv()

        api_key = os.environ.get("MARTIAN_API_KEY")
        base_url = os.environ.get("MARTIAN_BASE_URL", "https://api.withmartian.com/v1")

        if not api_key:
            raise ValueError("MARTIAN_API_KEY environment variable required")

        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = os.environ.get("MARTIAN_MODEL", "openai/gpt-4o-mini")

        print(f"Model: {self.model}")
        print(f"Base URL: {base_url}")
        print(f"Batch size: {BATCH_SIZE}")

    async def call_llm(self, prompt: str, max_retries: int = 3) -> dict:
        """Call LLM API with retry logic."""
        for attempt in range(max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You extract code review issues from comments. Always respond with valid JSON.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                )

                content = response.choices[0].message.content.strip()

                # Remove markdown code blocks if present
                if content.startswith("```"):
                    content = content.split("```")[1]
                    if content.startswith("json"):
                        content = content[4:]
                    content = content.strip()

                result = json.loads(content)
                # Validate response has issues key
                if "issues" not in result:
                    result = {"issues": [], "error": "Missing issues key"}
                return result

            except json.JSONDecodeError as e:
                if attempt == max_retries - 1:
                    return {"issues": [], "error": f"JSON parse failed: {e}"}
                await asyncio.sleep(1)

            except Exception as e:
                if attempt == max_retries - 1:
                    return {"issues": [], "error": str(e)}
                await asyncio.sleep(2**attempt)

        return {"issues": [], "error": "Max retries exceeded"}

    async def extract_from_comment(self, comment_body: str) -> dict:
        """Extract issues from a single comment. Returns dict with issues and optional error."""
        if not comment_body or len(comment_body.strip()) < 20:
            return {"issues": [], "skipped": True}

        prompt = EXTRACT_PROMPT.format(comment=comment_body)
        return await self.call_llm(prompt)


def _clean_comment_body(body: str) -> str:
    """Strip hidden HTML comments that carry bot metadata rather than visible review text."""
    return _HTML_COMMENT_RE.sub("", body).strip()


def _format_comment_header(path: str | None, line: int | None) -> str:
    """Format the comment-type header for a review comment block."""
    if not path:
        return "[SUMMARY]"
    return f"[INLINE {path}:{line}]" if line is not None else f"[INLINE {path}]"


def get_all_comment_text(review_comments: list[dict]) -> str:
    """Combine all comment bodies into a single labeled text for extraction.

    Inline comments preserve their file path and line number so extraction retains
    location context even when the comment body does not repeat the filename.
    Non-inline review bodies and PR comments are labeled as ``[SUMMARY]`` so the
    extractor can distinguish top-level overviews from inline findings.
    """
    blocks = []
    for c in review_comments:
        raw_body = c.get("body")
        if not raw_body:
            continue
        body = _clean_comment_body(raw_body)
        if not body:
            continue
        header = _format_comment_header(c.get("path"), c.get("line"))
        blocks.append(f"{header}\n{body}")
    return "\n\n---\n\n".join(blocks)


async def process_batch(tasks: list, batch_size: int = BATCH_SIZE) -> list:
    """Process async tasks in batches."""
    results = []
    for i in range(0, len(tasks), batch_size):
        batch = tasks[i : i + batch_size]
        batch_results = await asyncio.gather(*batch, return_exceptions=True)
        results.extend(batch_results)
        if i + batch_size < len(tasks):
            await asyncio.sleep(0.2)
    return results


async def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract candidate comments from reviews")
    parser.add_argument("--tool", help="Only process specific tool")
    parser.add_argument("--limit", type=int, help="Limit number of extractions")
    parser.add_argument("--force", action="store_true", help="Re-extract even if candidates exist")
    args = parser.parse_args()

    if not BENCHMARK_DATA_FILE.exists():
        print(f"Error: {BENCHMARK_DATA_FILE} not found")
        return

    with open(BENCHMARK_DATA_FILE) as f:
        data = json.load(f)

    print(f"Loaded {len(data)} PRs")

    extractor = CandidateExtractor()

    # Load/init model-specific candidates file
    model_dir = get_model_dir()
    candidates_file = model_dir / "candidates.json"
    print(f"Candidates file: {candidates_file}")

    if candidates_file.exists():
        with open(candidates_file) as f:
            all_candidates = json.load(f)
    else:
        all_candidates = {}

    # Handle --force: clear candidates for specified tool (or all)
    if args.force:
        if args.tool:
            for golden_url in all_candidates:
                all_candidates[golden_url].pop(args.tool, None)
            print(f"Cleared candidates for tool: {args.tool}")
        else:
            all_candidates = {}
            print("Cleared all candidates")

    # Collect all reviews that need LLM extraction
    extraction_tasks = []  # (golden_url, tool, all_comments_text)

    for golden_url, entry in data.items():
        for review in entry.get("reviews", []):
            tool = review["tool"]

            if args.tool and tool != args.tool:
                continue

            # Skip if already has candidates for this (golden_url, tool)
            if golden_url in all_candidates and tool in all_candidates[golden_url]:
                continue

            comments = review.get("review_comments", [])
            all_text = get_all_comment_text(comments)

            if all_text and len(all_text.strip()) >= 20:
                extraction_tasks.append((golden_url, tool, all_text))

    if args.limit:
        extraction_tasks = extraction_tasks[: args.limit]

    print(f"Reviews needing LLM extraction: {len(extraction_tasks)}")

    if not extraction_tasks:
        print("Nothing to process.")
        return

    # Create async tasks for LLM extractions
    async_tasks = [extractor.extract_from_comment(text) for _, _, text in extraction_tasks]

    print(f"Processing {len(async_tasks)} extractions in batches of {BATCH_SIZE}...")

    # Process all in parallel batches
    results = await process_batch(async_tasks)

    # Apply results and save
    success_count = 0
    error_count = 0

    for idx, result in enumerate(results):
        golden_url, tool, _ = extraction_tasks[idx]

        # Handle exceptions from gather
        if isinstance(result, Exception):
            print(f"  Error for {tool}: {result}")
            error_count += 1
            continue

        # Check for API errors
        if result.get("error"):
            print(f"  Error for {tool}: {result['error']}")
            error_count += 1
            continue

        # Build candidates from extracted issues
        candidates = []
        for issue in result.get("issues", []):
            candidates.append(
                {
                    "text": issue,
                    "path": None,
                    "line": None,
                    "source": "extracted",
                }
            )

        # Save candidates
        if golden_url not in all_candidates:
            all_candidates[golden_url] = {}
        all_candidates[golden_url][tool] = candidates
        success_count += 1

        # Save periodically (every 50 successful extractions)
        if success_count % 50 == 0:
            with open(candidates_file, "w") as f:
                json.dump(all_candidates, f, indent=2)
            print(f"  Saved progress: {success_count} successful, {error_count} errors")

    # Final save
    with open(candidates_file, "w") as f:
        json.dump(all_candidates, f, indent=2)

    print("\nDone!")
    print(f"  Successful: {success_count}")
    print(f"  Errors: {error_count}")
    print(f"  Data saved to {candidates_file}")


if __name__ == "__main__":
    asyncio.run(main())
