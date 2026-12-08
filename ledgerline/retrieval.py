"""Policy retrieval: pick the policy section most relevant to a ticket.

The policy is a few hundred words, so it could simply be pasted whole into every prompt.
Retrieving one section instead keeps prompts short and makes the cited policy line explicit.
At this size keyword overlap is enough; embeddings would be the upgrade for a long policy
library. That trade-off is the point worth explaining, not the algorithm.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

STOP = set("a an the and or to of in on for is are be it you your we our with this that at by from as can if".split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return [w.rstrip("s") for w in words if w not in STOP and len(w) > 2]


def load_sections(policy_path: str | Path) -> dict[str, str]:
    """Split a markdown policy into {heading: body} on '## ' headings."""
    text = Path(policy_path).read_text(encoding="utf-8")
    sections, current = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"
    return {k: v.strip() for k, v in sections.items()}


def best_section(query: str, sections: dict[str, str]) -> tuple[str, str]:
    """Return (heading, body) with the largest token overlap; the heading counts double."""
    q = Counter(tokens(query))
    def score(item):
        head, body = item
        doc = Counter(tokens(body)) + Counter(tokens(head) * 2)
        return sum(min(q[t], doc[t]) for t in q)
    return max(sections.items(), key=score)
