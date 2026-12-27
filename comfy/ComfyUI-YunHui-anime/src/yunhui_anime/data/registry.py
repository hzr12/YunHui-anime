"""Dataset registry: two buckets (SFW / NSFW), deterministic mixing, HF streaming.

User's plan (2026-12-26):
  * first training set: NSFW 2.5M images + SFW 3.0M images  (ratio 5:6)
  * datasets are NOT downloaded; they are streamed from hf-mirror at train time
  * SFW bucket = general + sensitive ; NSFW bucket = questionable + explicit
  * the NSFW bucket has no aesthetic/quality filtering; the only absolute legal
    floor kept is: no content sexualising minors (this is not negotiable).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DatasetEntry:
    repo: str                    # e.g. "nyanko-devs/danbooru2026"
    bucket: str                  # "sfw" | "nsfw"
    kind: str = "tar"            # "tar" (webdataset-style tar shards with .webp) | "parquet"
    split: str = "train"
    enabled: bool = True
    weight: float = 1.0
    notes: str = ""


# ---- first milestone (user, 2026-12-26): NSFW 2.5M + SFW 3.0M -------------
# Counts below are capacity estimates from metadata rating counts (docs/PLAN.md §3.5);
# the loader samples exactly `target` images per bucket via deterministic shard order.
MILESTONE_2_5M_3M = {
    "sfw_target": 3_000_000,
    "nsfw_target": 2_500_000,
    "entries": [
        DatasetEntry("nyanko-devs/danbooru2026", "sfw",
                     notes="general+sensitive rows of the danbooru2026 tar shards (~9.36M available)"),
        DatasetEntry("nyanko-devs/gelbooru2026", "sfw",
                     notes="general+sensitive rows, deduped vs danbooru2026 (~1.64M available)"),
        DatasetEntry("nyanko-devs/danbooru2026", "nsfw",
                     notes="questionable+explicit rows (~2.38M available)"),
        DatasetEntry("nyanko-devs/gelbooru2026", "nsfw",
                     notes="questionable+explicit rows (~2.14M available)"),
    ],
}

# rating mapping (danbooru 4-level)
SFW_RATINGS = {"g", "s", "general", "sensitive"}
NSFW_RATINGS = {"q", "e", "questionable", "explicit"}

# hard legal floor — the only filter in the NSFW bucket
MINOR_TAG_BLOCKLIST = {
    "loli", "lolicon", "shota", "shotacon", "child", "childlike", "toddler", "infant",
    "underage", "baby", "elementary_school", "kindergarten", "preschool",
}


def rating_bucket(rating: str) -> str | None:
    r = (rating or "").strip().lower()
    if r in SFW_RATINGS:
        return "sfw"
    if r in NSFW_RATINGS:
        return "nsfw"
    return None


def has_minor_tag(tags) -> bool:
    if not tags:
        return False
    for t in tags:
        t = str(t).strip().lower()
        if t in MINOR_TAG_BLOCKLIST or any(k in t for k in ("loli", "shota", "underage")):
            return True
    return False
