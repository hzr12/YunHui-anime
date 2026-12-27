"""Two-bucket streaming dataset: SFW 3.0M + NSFW 2.5M (first milestone).

Flow:
    SQLite index (data/index.py) gives (id, source, caption) per bucket.
    For each tar shard in order, stream members over HTTP and keep wanted ids.
    Images are decoded/resized on the fly; no dataset is downloaded.

Member naming verified on hf-mirror (2026-12-26):
    shard = id % 1000, member = "<shard:04d>/<id>.webp" inside "original/data-<shard:04d>.tar".
"""
from __future__ import annotations

import os
from pathlib import Path

from torch.utils.data import IterableDataset

from .streaming import StreamingTarShards, _resize_pil


class BucketMixtureStream(IterableDataset):
    """Yields {"image": PIL, "caption": str, "bucket": str, "id": int, "source": str}."""

    def __init__(self, index_dir: str | os.PathLike, sfw_target: int = 3_000_000,
                 nsfw_target: int = 2_500_000, max_side: int = 1024, max_pixels: int = 1024 * 1024,
                 seed: int = 0, shard_queue: list[tuple[str, int]] | None = None,
                 max_steps: int | None = None, db_name: str = "index.sqlite",
                 nl_ratio: float | None = None, nl_e621_ratio: float | None = None):
        # nl_ratio: fraction of samples drawn from natural-language (essence) captions.
        # None -> auto: 0.35 when INCLUDE_ESSENCE=1 and an essence index exists.
        # nl_e621_ratio: fraction *within the NL pool* that comes from e621 content.
        # None -> auto: 0.15 when an e621 pool exists, else 0.
        self.nl_ratio = nl_ratio
        self.nl_e621_ratio = nl_e621_ratio
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / db_name
        self.targets = {"sfw": sfw_target, "nsfw": nsfw_target}
        self.max_side = max_side
        self.max_pixels = max_pixels
        self.seed = seed
        self.shard_queue = shard_queue
        self.max_steps = max_steps
        self._selection = None

    def selection(self, reload: bool = False) -> dict:
        """{"src": {id: (bucket, caption)}} for the target counts."""
        if self._selection is not None and not reload:
            return self._selection
        from .index import select_ids
        sel: dict[str, dict[int, tuple[str, str]]] = {}
        for bucket in ("sfw", "nsfw"):
            rows = select_ids(self.db_path, bucket, self.targets[bucket])
            for iid, src, cap in rows:
                sel.setdefault(src, {})[iid] = (bucket, cap)
        if os.environ.get("INCLUDE_ESSENCE") == "1":
            ep = self.index_dir / "index_essence.sqlite"
            if ep.exists():
                import sqlite3
                con = sqlite3.connect(str(ep))
                for md5, src, bucket, rating, cap in con.execute(
                        "SELECT md5, source, bucket, rating, caption FROM entries WHERE bucket='safe'"):
                    # essence captions are natural language; split by source so that
                    # e621 (furry) content can be sampled at its own ratio
                    pool = "booru-essence-2026-e621" if (src or "").lower() == "e621" \
                        else "booru-essence-2026"
                    sel.setdefault(pool, {})[md5] = ("sfw", cap)
                con.close()
        self._selection = sel
        return sel

    def _shards(self):
        if self.shard_queue is not None:
            return self.shard_queue
        out = [(src, s) for src in ("danbooru2026", "gelbooru2026") for s in range(1000)]
        if os.environ.get("INCLUDE_ESSENCE") == "1":
            out += [("booru-essence-2026", i) for i in range(48)]
            out += [("booru-essence-2026-e621", i) for i in range(48)]
        return out

    def _resolve_nl_ratio(self) -> float:
        if self.nl_ratio is not None:
            return max(0.0, min(1.0, float(self.nl_ratio)))
        if os.environ.get("INCLUDE_ESSENCE") != "1":
            return 0.0
        ep = self.index_dir / "index_essence.sqlite"
        return 0.35 if ep.exists() else 0.0

    def _resolve_nl_e621_ratio(self) -> float:
        """Fraction of NL samples that come from the e621 pool (default 0.15)."""
        if self.nl_e621_ratio is not None:
            return max(0.0, min(1.0, float(self.nl_e621_ratio)))
        if os.environ.get("INCLUDE_ESSENCE") != "1":
            return 0.0
        ep = self.index_dir / "index_essence.sqlite"
        if not ep.exists():
            return 0.0
        import sqlite3
        con = sqlite3.connect(str(ep))
        n_e621 = con.execute(
            "SELECT COUNT(*) FROM entries WHERE bucket='safe' AND lower(source)='e621'").fetchone()[0]
        con.close()
        return 0.15 if n_e621 > 0 else 0.0

    def __iter__(self):
        """Strict per-sample mixing via a global sample counter.

        The k-th yielded sample (0-indexed) is natural language iff
            floor((k+1) * nl_ratio) > floor(k * nl_ratio)
        which yields exactly floor(N * nl_ratio) NL samples over N samples --
        deterministic, independent of shard/visit structure, no RNG variance.

        Within the NL samples, the e621 sub-pool is drawn with the same strict
        counter technique at nl_e621_ratio (counted over NL samples only).
        """
        from io import BytesIO
        import random as _random
        sel = self.selection()
        streamer = StreamingTarShards()
        rng = _random.Random(self.seed)
        nl_ratio = self._resolve_nl_ratio()
        nl_e621_ratio = self._resolve_nl_e621_ratio()
        essence_ids = set(sel.get("booru-essence-2026", {}).keys())
        e621_ids = set(sel.get("booru-essence-2026-e621", {}).keys())
        nl_available = bool(essence_ids or e621_ids) and nl_ratio > 0

        sample_index = 0   # total samples yielded
        nl_index = 0       # NL samples yielded (for e621 sub-ratio)

        def _nl_due(k: int) -> bool:
            return int((k + 1) * nl_ratio) > int(k * nl_ratio)

        def _e621_due(j: int) -> bool:
            return nl_e621_ratio > 0 and int((j + 1) * nl_e621_ratio) > int(j * nl_e621_ratio)

        def _pick_nl_pool():
            if e621_ids and _e621_due(nl_index):
                return "booru-essence-2026-e621"
            return "booru-essence-2026"

        def _fetch_nl(pool: str, hint_shard: int):
            """Fetch one image+caption from the essence pool (round-robin shards)."""
            want = sel.get(pool) or {}
            if not want:
                return None
            try:
                from .streaming import _HTTPStream
                import tarfile as _tf
                url = streamer.shard_url(pool, hint_shard % 48)
                stream = _HTTPStream(url, streamer.s)
                with _tf.open(fileobj=stream, mode="r|") as tf:
                    for m in tf:
                        if not m.isfile():
                            continue
                        name = m.name
                        if not (name.endswith(".png") or name.endswith(".jpg")
                                or name.endswith(".jpeg")):
                            continue
                        stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                        if stem not in want:
                            continue
                        f = tf.extractfile(m)
                        if f is None:
                            continue
                        data = f.read()
                        from PIL import Image
                        try:
                            img = Image.open(BytesIO(data))
                            img.load()
                        except Exception:
                            continue
                        img = _resize_pil(img, self.max_side, self.max_pixels)
                        if img is None:
                            continue
                        bucket, caption = want[stem]
                        return {"image": img, "caption": caption, "bucket": bucket,
                                "id": stem, "source": pool, "shard": hint_shard % 48}
            except Exception as e:
                print(f"[mixture] NL fetch {pool} failed: {type(e).__name__}: {e}")
            return None

        def _emit_nl(hint_shard: int):
            nonlocal sample_index, nl_index
            pool = _pick_nl_pool()
            sample = _fetch_nl(pool, hint_shard)
            if sample is None:
                return False
            sample_index += 1
            nl_index += 1
            yield sample

        for src, shard in self._shards():
            is_essence_pool = src in ("booru-essence-2026", "booru-essence-2026-e621")
            if is_essence_pool:
                # essence shards are only a source for NL samples. Serve at most the
                # number of NL slots due at visit entry (bounded, no infinite loop).
                k0 = sample_index
                due_at_entry = int((k0 + 1) * nl_ratio) - int(k0 * nl_ratio) if nl_available else 0
                # plus all future due slots within this visit's capacity
                served = 0
                while nl_available and served < 64 and _nl_due(sample_index):
                    emitted = False
                    for sample in _emit_nl(shard):
                        emitted = True
                        yield sample
                        served += 1
                    if not emitted:
                        break
                    if self.max_steps and sample_index >= self.max_steps:
                        return
                continue

            wanted = sel.get(src) or {}
            if not wanted:
                continue
            want = {i: v for i, v in wanted.items() if i % 1000 == shard}
            if not want:
                continue
            try:
                for iid, data in streamer.iter_shard(src, shard, want_ids=set(want.keys())):
                    if self.max_steps and sample_index >= self.max_steps:
                        return
                    # strict counter decides NL vs tag for THIS sample slot
                    if nl_available and _nl_due(sample_index):
                        emitted = False
                        for sample in _emit_nl(shard):
                            emitted = True
                            yield sample
                        if emitted:
                            continue
                        # NL fetch failed -> fall through to tag sample
                    from PIL import Image
                    try:
                        img = Image.open(BytesIO(data))
                        img.load()
                    except Exception:
                        continue
                    img = _resize_pil(img, self.max_side, self.max_pixels)
                    if img is None:
                        continue
                    bucket, caption = want[iid]
                    sample_index += 1
                    yield {"image": img, "caption": caption, "bucket": bucket, "id": iid,
                           "source": src, "shard": shard}
            except Exception as e:
                print(f"[mixture] shard {src}/{shard} failed: {type(e).__name__}: {e}")
                continue
