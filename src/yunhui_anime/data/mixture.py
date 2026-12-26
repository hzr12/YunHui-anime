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
        from io import BytesIO
        import random as _random
        sel = self.selection()
        streamer = StreamingTarShards()
        step = 0
        seen = 0
        rng = _random.Random(self.seed)
        nl_ratio = self._resolve_nl_ratio()
        nl_e621_ratio = self._resolve_nl_e621_ratio()
        essence_ids = set(sel.get("booru-essence-2026", {}).keys())
        e621_ids = set(sel.get("booru-essence-2026-e621", {}).keys())
        tag_ids = {src: set(ids.keys()) for src, ids in sel.items()
                   if src not in ("booru-essence-2026", "booru-essence-2026-e621")}
        for src, shard in self._shards():
            # when drawing NL samples, skip tag-shard iteration entirely for this shard
            if nl_ratio > 0 and rng.random() < nl_ratio and (essence_ids or e621_ids):
                # within the NL pool, e621 content is drawn at nl_e621_ratio
                use_e621 = bool(e621_ids) and rng.random() < nl_e621_ratio
                pool = "booru-essence-2026-e621" if use_e621 else "booru-essence-2026"
                # serve one NL sample from essence (round-robin over its shards)
                shard_list = [s for s in range(48)]
                target_shard = shard_list[shard % 48]
                want = {i: v for i, v in sel[pool].items()}
                try:
                    from .streaming import _HTTPStream
                    import tarfile as _tf
                    url = streamer.shard_url("booru-essence-2026", target_shard)
                    stream = _HTTPStream(url, streamer.s)
                    with _tf.open(fileobj=stream, mode="r|") as tf:
                        for m in tf:
                            if not m.isfile():
                                continue
                            name = m.name
                            if not (name.endswith(".png") or name.endswith(".jpg") or name.endswith(".jpeg")):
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
                            yield {"image": img, "caption": caption, "bucket": bucket,
                                   "id": stem, "source": pool, "shard": target_shard}
                            step += 1
                            seen += 1
                            if self.max_steps and step >= self.max_steps:
                                return
                except Exception as e:
                    print(f"[mixture] NL essence shard {target_shard} failed: {type(e).__name__}: {e}")
                continue
            if src in ("booru-essence-2026", "booru-essence-2026-e621"):
                continue  # essence pools are served only through the NL branch
            wanted = sel.get(src) or {}
            if not wanted:
                continue
            # only ids that live in this shard (numeric ids use id % 1000 == shard;
            # essence md5 ids are pre-grouped per shard, no filter needed)
            if src == "booru-essence-2026":
                want = wanted
            else:
                want = {i: v for i, v in wanted.items() if i % 1000 == shard}
            if not want:
                continue
            try:
                if src == "booru-essence-2026":
                    # members are named <md5>.png/.json/.txt; iterate raw members
                    from .streaming import _HTTPStream
                    url = streamer.shard_url(src, shard)
                    stream = _HTTPStream(url, streamer.s)
                    import tarfile as _tf
                    with _tf.open(fileobj=stream, mode="r|") as tf:
                        for m in tf:
                            if not m.isfile():
                                continue
                            name = m.name
                            if not (name.endswith(".png") or name.endswith(".jpg") or name.endswith(".jpeg")):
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
                            yield {"image": img, "caption": caption, "bucket": bucket,
                                   "id": stem, "source": src, "shard": shard}
                            step += 1
                            seen += 1
                            if self.max_steps and step >= self.max_steps:
                                return
                    continue
                for iid, data in streamer.iter_shard(src, shard, want_ids=set(want.keys())):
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
                    yield {"image": img, "caption": caption, "bucket": bucket, "id": iid,
                           "source": src, "shard": shard}
                    step += 1
                    seen += 1
                    if self.max_steps and step >= self.max_steps:
                        return
            except Exception as e:
                print(f"[mixture] shard {src}/{shard} failed: {type(e).__name__}: {e}")
                continue
