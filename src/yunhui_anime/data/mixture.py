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
                 max_steps: int | None = None, db_name: str = "index.sqlite"):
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
                for md5, bucket, rating, cap in con.execute(
                        "SELECT md5, bucket, rating, caption FROM entries WHERE bucket='safe'"):
                    # essence captions are natural language; use them directly
                    sel.setdefault("booru-essence-2026", {})[md5] = ("sfw", cap)
                con.close()
        self._selection = sel
        return sel

    def _shards(self):
        if self.shard_queue is not None:
            return self.shard_queue
        out = [(src, s) for src in ("danbooru2026", "gelbooru2026") for s in range(1000)]
        if os.environ.get("INCLUDE_ESSENCE") == "1":
            out += [("booru-essence-2026", i) for i in range(48)]
        return out

    def __iter__(self):
        from io import BytesIO
        sel = self.selection()
        streamer = StreamingTarShards()
        step = 0
        seen = 0
        for src, shard in self._shards():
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
