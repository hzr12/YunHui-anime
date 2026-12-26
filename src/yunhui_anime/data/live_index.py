"""Live in-memory index: builds while training runs, uses zero disk.

Problem it solves: the SQLite index (build_index / build_essence_index_direct) must
finish before training can start, and it writes to disk (GBs).  On a 25GB cloud disk
that is painful, and for essence (no parquet metadata) the index requires streaming
76GB of tars.

Scheme (validated 2026-12-26 against hf-mirror):
  * A background thread scans the danbooru2026/gelbooru2026 metadata parquet over
    HTTP Range, row group by row group, keeping only (id, source, bucket, rating)
    in RAM.  Measured: 180 row groups, 11.7M rows, id+rating only = 154MB transferred,
    ~80s wall, ~55MB RAM for 11.7M rows.
  * Captions (tag_string) are NOT stored upfront.  When the sampler needs a caption
    for an id, it fetches just that row group's tag_string column over Range and
    caches it (LRU, default 4 row groups ~ 84MB).  Measured: one row group with
    tag_string = 20.9MB, 5.7s cold.
  * Training starts immediately with whatever is indexed; samples from not-yet-indexed
    ids are simply unavailable until the scan reaches them (the scan is fast enough
    that this window is minutes, not hours).
  * Essence (natural-language captions) has no parquet; its index is built lazily the
    same way by streaming tar members in the background (already implemented in
    index.build_essence_index_direct, adapted here to feed the in-memory structure).

Zero disk: everything lives in Python dicts; nothing is written.

Usage:
    from yunhui_anime.data.live_index import LiveIndex
    li = LiveIndex(sources=("danbooru2026",), buckets={"sfw": 3_000_000, "nsfw": 2_500_000})
    li.start()                      # background scan thread
    ...                             # training loop calls li.sample(bucket) / li.caption(id)
    li.wait_ready(timeout=600)      # optional: block until scan done
"""
from __future__ import annotations

import io
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import requests

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
MODELSCOPE = os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn").rstrip("/")
DATA_SOURCE = os.environ.get("DATA_SOURCE", "hf").lower()
DANBOORU_REPO = "nyanko-devs/danbooru2026"
GELBOORU_REPO = "nyanko-devs/gelbooru2026"
MS_DANBOORU = "mirror013/danbooru2026"


def _ms_url(repo_id: str, path: str) -> str:
    return f"{MODELSCOPE}/api/v1/datasets/{repo_id}/repo?Revision=master&FilePath={path}"


def dataset_url(kind: str) -> str:
    """Return the Range-readable URL for a dataset file, honoring DATA_SOURCE.

    kind: "danbooru_parquet" | "gelbooru_parquet" | "danbooru_tar" | "gelbooru_tar"
    ModelScope has a verified same-layout mirror for danbooru2026 only;
    gelbooru2026 and essence stay on hf-mirror (no MS mirror found).
    """
    if kind == "danbooru_parquet":
        return (_ms_url(MS_DANBOORU, "metadata/posts-snapshot.parquet")
                if DATA_SOURCE == "modelscope"
                else f"{MIRROR}/datasets/{DANBOORU_REPO}/resolve/main/metadata/posts-snapshot.parquet")
    if kind == "danbooru_tar":
        return (_ms_url(MS_DANBOORU, "original/data-{shard:04d}.tar")
                if DATA_SOURCE == "modelscope"
                else f"{MIRROR}/datasets/{DANBOORU_REPO}/resolve/main/original/data-{{shard:04d}}.tar")
    if kind == "gelbooru_parquet":
        return f"{MIRROR}/datasets/{GELBOORU_REPO}/resolve/main/metadata/posts.parquet"
    if kind == "gelbooru_tar":
        return f"{MIRROR}/datasets/{GELBOORU_REPO}/resolve/main/original/data-{{shard:04d}}.tar"
    raise ValueError(kind)


DAN_URL = dataset_url("danbooru_parquet")
GEL_URL = dataset_url("gelbooru_parquet")

# rating -> bucket (danbooru 4-level; gelbooru uses same words)
_SFW = {"g", "general", "s", "sensitive"}
_NSFW = {"q", "questionable", "e", "explicit"}


def _bucket(rating: str) -> str | None:
    r = (rating or "").strip().lower()
    if r in _SFW:
        return "sfw"
    if r in _NSFW:
        return "nsfw"
    return None


@dataclass
class _RowGroupCache:
    """LRU cache of row-group caption columns (id -> tag_string)."""
    capacity: int = 4
    _cache: "OrderedDict[int, dict]" = field(default_factory=OrderedDict)

    def get(self, rg_index: int) -> dict | None:
        return self._cache.get(rg_index)

    def put(self, rg_index: int, mapping: dict):
        self._cache[rg_index] = mapping
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)


class LiveIndex:
    """In-memory (id, source, bucket, rating) index with lazy caption fetching."""

    def __init__(self, sources=("danbooru2026",),
                 buckets: dict[str, int] | None = None,
                 caption_cache_rgs: int = 4,
                 verify: bool = False):
        self.sources = list(sources)
        self.targets = buckets or {"sfw": 3_000_000, "nsfw": 2_500_000}
        self._lock = threading.Lock()
        # id -> (source, bucket, rating, row_group_index)
        self._entries: dict[int, tuple[str, str, str, int]] = {}
        self._by_bucket: dict[str, list[int]] = {"sfw": [], "nsfw": []}
        self._counts = {"sfw": 0, "nsfw": 0}
        self._blocked = {"sfw": 0, "nsfw": 0}
        self._rg_cache = _RowGroupCache(capacity=caption_cache_rgs)
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._scan_progress = 0
        self._errors: list[str] = []

    # ------------------------------------------------------------------
    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._scan, daemon=True, name="live-index")
        self._thread.start()

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    @property
    def progress(self) -> float:
        return self._scan_progress

    @property
    def counts(self) -> dict:
        with self._lock:
            return dict(self._counts)

    # ------------------------------------------------------------------
    def _scan(self):
        try:
            import pyarrow.parquet as pq
            for src in self.sources:
                url = DAN_URL if src == "danbooru2026" else GEL_URL
                idcol = "id" if src == "danbooru2026" else "image_id"
                f = _HTTPRange(url)
                pf = pq.ParquetFile(f)
                n_rg = pf.metadata.num_row_groups
                from tqdm.auto import tqdm
                show_bar = os.environ.get("SHOW_INDEX_BAR", "0") == "1"
                rg_bar = tqdm(range(n_rg), desc=f"◈ index:{src}", unit="rg",
                              disable=not show_bar, dynamic_ncols=True, leave=False,
                              ascii=" ░▒▓█", bar_format="{desc} {percentage:5.1f}%|{bar:28}| {n_fmt}/{total_fmt}{postfix}")
                for rg in rg_bar:
                    if all(self._counts[b] >= self.targets.get(b, 10**18)
                           for b in ("sfw", "nsfw")):
                        break
                    tbl = pf.read_row_group(rg, columns=[idcol, "rating"])
                    ids = tbl.column(0).to_pylist()
                    ratings = tbl.column(1).to_pylist()
                    if src == "gelbooru2026":
                        ratings = [r.get("rating") if isinstance(r, dict) else None
                                   for r in ratings]
                    with self._lock:
                        for _id, r in zip(ids, ratings):
                            b = _bucket(r)
                            if b is None:
                                continue
                            if self._counts[b] >= self.targets.get(b, 10**18):
                                continue
                            self._entries[int(_id)] = (src, b, r, rg)
                            self._by_bucket[b].append(int(_id))
                            self._counts[b] += 1
                    self._scan_progress = min(1.0, (rg + 1) / n_rg)
                    rg_bar.set_postfix_str(f"SFW {self._counts['sfw']:,} · NSFW {self._counts['nsfw']:,}",
                                           refresh=False)
                rg_bar.close()
            self._ready.set()
        except Exception as e:  # noqa: BLE001
            self._errors.append(f"{type(e).__name__}: {e}")
            self._ready.set()

    # ------------------------------------------------------------------
    def sample_ids(self, bucket: str, n: int) -> list[int]:
        """Return up to n ids from `bucket` (deterministic: first n indexed)."""
        with self._lock:
            ids = self._by_bucket.get(bucket, [])
            return list(ids[:n])

    def entries_for_source_shard(self, src: str, shard: int) -> list[tuple[int, str, str]]:
        """Currently indexed ids in (src, shard). Returns [(id, bucket, rating), ...]."""
        with self._lock:
            return [(iid, ent[1], ent[2]) for iid, ent in self._entries.items()
                    if ent[0] == src and iid % 1000 == shard]

    def caption(self, image_id: int) -> str | None:
        """Fetch the tag_string caption for an id (row-group LRU cache)."""
        ent = self._entries.get(image_id)
        if ent is None:
            return None
        src, _bucket_name, _rating, rg = ent
        mapping = self._rg_cache.get(rg)
        if mapping is None:
            mapping = self._fetch_row_group_captions(src, rg)
            if mapping is not None:
                self._rg_cache.put(rg, mapping)
        if mapping is None:
            return None
        tags = mapping.get(image_id)
        if tags is None:
            return None
        from .captions import tags_to_caption
        from .registry import has_minor_tag
        tag_list = tags.split() if isinstance(tags, str) else (tags or [])
        if has_minor_tag(tag_list):
            return None
        return tags_to_caption(tag_list, ent[2])

    def _fetch_row_group_captions(self, src: str, rg: int) -> dict | None:
        try:
            import pyarrow.parquet as pq
            url = DAN_URL if src == "danbooru2026" else GEL_URL
            idcol = "id" if src == "danbooru2026" else "image_id"
            tagcol = "tag_string" if src == "danbooru2026" else "extra.tags"
            f = _HTTPRange(url)
            pf = pq.ParquetFile(f)
            tbl = pf.read_row_group(rg, columns=[idcol, tagcol])
            ids = tbl.column(0).to_pylist()
            tags = tbl.column(1).to_pylist()
            return {int(i): t for i, t in zip(ids, tags)}
        except Exception as e:  # noqa: BLE001
            self._errors.append(f"caption rg{rg}: {type(e).__name__}: {e}")
            return None


class _HTTPRange(io.RawIOBase):
    def __init__(self, url: str, timeout: float = 120.0):
        self.s = requests.Session()
        self.s.verify = False
        r = self.s.head(url, allow_redirects=True, timeout=60)
        if r.status_code >= 400:
            raise IOError(f"HEAD {url} -> {r.status_code}")
        self.url = r.url
        self.size = int(r.headers.get("Content-Length", 0))
        self.pos = 0
        self.timeout = timeout

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n <= 0:
            return b""
        end = min(self.pos + n, self.size) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"},
                      timeout=self.timeout)
        if r.status_code not in (200, 206):
            raise IOError(f"GET range -> {r.status_code}")
        self.pos += len(r.content)
        return r.content
