"""Low-level parsing and formatting helpers for TradingMemoryLog.

Extracted so TradingMemoryLog stays focused on the lifecycle (store,
load, update) while the regex/formatting details live independently.
"""

from __future__ import annotations

import re
from typing import List, Optional

# Separator between entries — uses an HTML comment that will never appear
# in LLM prose output, safe as a hard delimiter in the markdown file.
SEPARATOR = "\n\n<!-- ENTRY_END -->\n\n"

# Precompiled patterns — avoids re-compilation on every load_entries() call.
_DECISION_RE = re.compile(r"DECISION:\n(.*?)(?=\nREFLECTION:|\Z)", re.DOTALL)
_REFLECTION_RE = re.compile(r"REFLECTION:\n(.*?)$", re.DOTALL)


def parse_entry(raw: str) -> Optional[dict]:
    """Parse a single raw entry block into a dict.

    Returns None if the block is malformed or empty.
    """
    lines = raw.strip().splitlines()
    if not lines:
        return None
    tag_line = lines[0].strip()
    if not (tag_line.startswith("[") and tag_line.endswith("]")):
        return None
    fields = [f.strip() for f in tag_line[1:-1].split("|")]
    if len(fields) < 4:
        return None
    entry = {
        "date":     fields[0],
        "ticker":   fields[1],
        "rating":   fields[2],
        "pending":  fields[3] == "pending",
        "raw":      fields[3] if fields[3] != "pending" else None,
        "alpha":    fields[4] if len(fields) > 4 else None,
        "holding":  fields[5] if len(fields) > 5 else None,
    }
    body = "\n".join(lines[1:]).strip()
    decision_match = _DECISION_RE.search(body)
    reflection_match = _REFLECTION_RE.search(body)
    entry["decision"] = decision_match.group(1).strip() if decision_match else ""
    entry["reflection"] = reflection_match.group(1).strip() if reflection_match else ""
    return entry


def format_full(entry: dict) -> str:
    """Format an entry with both DECISION and REFLECTION sections."""
    raw = entry["raw"] or "n/a"
    alpha = entry["alpha"] or "n/a"
    holding = entry["holding"] or "n/a"
    tag = (
        f"[{entry['date']} | {entry['ticker']} | {entry['rating']}"
        f" | {raw} | {alpha} | {holding}]"
    )
    parts = [tag, f"DECISION:\n{entry['decision']}"]
    if entry.get("reflection"):
        parts.append(f"REFLECTION:\n{entry['reflection']}")
    return "\n\n".join(parts)


def format_reflection_only(entry: dict) -> str:
    """Format an entry showing only the tag and reflection (for cross-ticker context)."""
    tag = (
        f"[{entry['date']} | {entry['ticker']} | {entry['rating']}"
        f" | {entry['raw'] or 'n/a'}]"
    )
    if entry.get("reflection"):
        return f"{tag}\n{entry['reflection']}"
    text = entry["decision"][:300]
    suffix = "..." if len(entry["decision"]) > 300 else ""
    return f"{tag}\n{text}{suffix}"


def apply_rotation(
    blocks: List[str],
    max_entries: Optional[int],
) -> List[str]:
    """Drop oldest resolved blocks when their count exceeds *max_entries*.

    Pending blocks (unresolved outcomes) are always kept.
    Returns *blocks* unchanged when rotation is disabled or under cap.
    """
    if not max_entries or max_entries <= 0:
        return blocks

    decisions = []
    for block in blocks:
        stripped = block.strip()
        if not stripped:
            decisions.append((block, False))
            continue
        tag_line = stripped.splitlines()[0].strip()
        is_resolved = (
            tag_line.startswith("[")
            and tag_line.endswith("]")
            and not tag_line.endswith("| pending]")
        )
        decisions.append((block, is_resolved))

    resolved_count = sum(1 for _, r in decisions if r)
    if resolved_count <= max_entries:
        return blocks

    to_drop = resolved_count - max_entries
    kept: List[str] = []
    for block, is_resolved in decisions:
        if is_resolved and to_drop > 0:
            to_drop -= 1
            continue
        kept.append(block)
    return kept
