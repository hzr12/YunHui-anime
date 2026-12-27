"""Caption building for YunHui-anime (from danbooru/gelbooru tags).

User policy: NSFW bucket has NO restriction (no quality/aesthetic filtering).
SFW bucket = general+sensitive; NSFW = questionable+explicit from danbooru/gelbooru.
We keep the natural rating cue as a prefix (safe/nsfw) so the model can be steered;
the rating tag is a content-class token, not a quality filter.
"""
from __future__ import annotations

import re


def tags_to_caption(tags, rating: str = "s", max_chars: int = 600) -> str:
    """Turn a tag list into a prompt string.

    Order: quality -> rating prefix -> general tags.  Spaces instead of underscores.
    """
    if isinstance(tags, str):
        tags = tags.split()
    tags = [t.strip().lower().replace("_", " ") for t in tags if t and t.strip()]
    # dedupe, keep order
    seen = set()
    out = []
    for t in tags:
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    r = (rating or "s").lower()
    prefix = "nsfw, " if r in ("e", "q", "explicit", "questionable") else "safe, "
    s = "best quality, " + prefix + ", ".join(out)
    return s[:max_chars]


def caption_for_sample(tags, rating, mode: str = "tags") -> str:
    if mode == "tags" or not tags:
        return tags_to_caption(tags, rating)
    if mode == "nl":
        # natural language: join a lead-in + tags (cheap template; no extra caption model at train time)
        return tags_to_caption(tags, rating, max_chars=600)
    return tags_to_caption(tags, rating)
