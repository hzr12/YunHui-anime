"""Zero-disk live training stream: index + captions computed concurrently with training.

Combines:
  * LiveIndex: background HTTP Range parquet scan builds (id, bucket, rating) in RAM;
    captions are fetched lazily per row group with an LRU cache.  Zero disk.
  * BucketMixtureStream mixing semantics (strict per-sample 35% NL + 15% e621 inside NL)
    via a shared helper.
  * Essence natural-language captions read directly from tar triples (<md5>.png +
    <md5>.json + <md5>.txt) encountered in the same streaming pass -- NO index needed.

Usage:
    stream = LiveTrainingStream(sources=("danbooru2026", "gelbooru2026"),
                                targets={"sfw": 3_000_000, "nsfw": 2_500_000},
                                nl_ratio=0.35, nl_e621_ratio=0.15,
                                include_essence=True)
    stream.start()
    for sample in stream:  # starts immediately while the index is still building
        ...
"""
from __future__ import annotations

import io
import math
import os
import random as _random
import tarfile
from pathlib import Path

import requests

from .captions import tags_to_caption
from .live_index import LiveIndex, MIRROR, DATA_SOURCE, MS_DANBOORU, _ms_url
from .registry import has_minor_tag
from .streaming import ESSENCE_REPO, _resize_pil


class LiveTrainingStream:
    """Iterable yielding {"image": PIL, "caption": str, "bucket": str, "source": str}.

    Zero disk: nothing is written; the live index lives in RAM (55MB for 11.7M ids,
    caption LRU ~84MB for 4 row groups), and tar shards are streamed over HTTP.
    """

    def __init__(self, sources=("danbooru2026", "gelbooru2026"),
                 targets: dict | None = None, nl_ratio: float = 0.35,
                 nl_e621_ratio: float = 0.15, include_essence: bool = True,
                 max_side: int = 1024, max_pixels: int = 1024 * 1024,
                 seed: int = 0, max_steps: int | None = None,
                 caption_cache_rgs: int = 4,
                 resolutions: list[int] | None = None,
                 resolution_weights: list[float] | None = None):
        self.sources = list(sources)
        self.targets = targets or {"sfw": 3_000_000, "nsfw": 2_500_000}
        self.nl_ratio = max(0.0, min(1.0, float(nl_ratio)))
        self.nl_e621_ratio = max(0.0, min(1.0, float(nl_e621_ratio)))
        self.include_essence = include_essence
        self.max_side = max_side
        self.max_pixels = max_pixels
        # mixed-resolution training: each yielded sample carries its own `res` hint
        self.resolutions = list(resolutions) if resolutions else None
        self.resolution_weights = list(resolution_weights) if resolution_weights else None
        self._res_rng = _random.Random(seed + 12345) if resolutions else None
        self.seed = seed
        self.max_steps = max_steps
        self.index = LiveIndex(sources=self.sources, buckets=self.targets,
                               caption_cache_rgs=caption_cache_rgs)
        self._session = requests.Session()
        self._session.verify = False
        self._started = False

    def start(self):
        if not self._started:
            self.index.start()
            self._started = True

    # ------------------------------------------------------------------
    def _tag_shard_url(self, src: str, shard: int) -> str:
        if src == "danbooru2026" and DATA_SOURCE == "modelscope":
            return _ms_url(MS_DANBOORU, f"original/data-{shard:04d}.tar")
        repo = "nyanko-devs/danbooru2026" if src == "danbooru2026" else "nyanko-devs/gelbooru2026"
        return f"{MIRROR}/datasets/{repo}/resolve/main/original/data-{shard:04d}.tar"

    def _essence_shard_url(self, shard: int) -> str:
        return f"{MIRROR}/datasets/{ESSENCE_REPO}/resolve/main/train-{shard:06d}.tar"

    def _get_stream(self, url: str, resume_from: int = 0):
        """HTTP stream with automatic Range resume on mid-stream disconnects.

        ~1.6GB tar shards occasionally break after hundreds of MB with
        ChunkedEncodingError / IncompleteRead.  We resume from the exact byte
        position already delivered using `Range: bytes=N-`, so no bytes are
        re-downloaded and tarfile never sees a truncated stream.
        """
        import time as _time
        def _open(start: int):
            headers = {"Range": f"bytes={start}-"} if start > 0 else None
            for attempt in range(9):
                try:
                    rr = self._session.get(url, stream=True, timeout=120, headers=headers)
                    if rr.status_code == 429:
                        ra = rr.headers.get("Retry-After")
                        wait = float(ra) if ra and ra.isdigit() else min(60.0, 2.0 * (2 ** attempt))
                        print(f"[live-stream] 429 rate-limited, retry in {wait:.0f}s (attempt {attempt+1}/9): {url[:90]}", flush=True)
                        rr.close()
                        _time.sleep(wait)
                        continue
                    rr.raise_for_status()
                    return rr, rr.iter_content(1 << 20)
                except Exception as e:
                    if attempt == 8:
                        raise
                    wait = min(60.0, 2.0 * (2 ** attempt))
                    print(f"[live-stream] open failed {type(e).__name__}, retry in {wait:.0f}s: {str(e)[:80]}", flush=True)
                    _time.sleep(wait)

        r, it = _open(resume_from)
        state = {"pos": resume_from, "retries": 0, "r": r}

        class S(io.RawIOBase):
            def readable(self):
                return True

            def _resume(self):
                state["retries"] += 1
                if state["retries"] > 6:
                    raise RuntimeError("too many stream resumes")
                try:
                    state["r"].close()
                except Exception:
                    pass
                nonlocal it
                state["r"], it = _open(state["pos"])

            def read(self, n=-1):
                nonlocal it
                if n is None or n < 0:
                    chunks = []
                    while True:
                        try:
                            c = next(it)
                            chunks.append(c)
                            state["pos"] += len(c)
                        except StopIteration:
                            break
                        except Exception:
                            self._resume()
                    return b"".join(chunks)
                out = bytearray()
                while len(out) < n:
                    try:
                        c = next(it)
                        use = c[:n - len(out)]
                        out += use
                        state["pos"] += len(use)
                    except StopIteration:
                        break
                    except Exception:
                        self._resume()
                return bytes(out)
        return S()

    def _decode_img(self, data: bytes):
        from PIL import Image
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            return None
        return _resize_pil(img, self.max_side, self.max_pixels)

    # ------------------------------------------------------------------
    def _tag_samples(self):
        """Yield samples from tag-source tar shards, using LiveIndex for ids/buckets."""
        for src in self.sources:
            for shard in range(1000):
                want = {i: (b, r) for i, b, r in
                        self.index.entries_for_source_shard(src, shard)}
                if not want:
                    # index hasn't reached this shard yet; wait briefly for background scan
                    self.index.wait_ready(timeout=2)
                    want = {i: (b, r) for i, b, r in
                            self.index.entries_for_source_shard(src, shard)}
                    if not want:
                        continue
                url = self._tag_shard_url(src, shard)
                try:
                    with tarfile.open(fileobj=self._get_stream(url), mode="r|") as tf:
                        for m in tf:
                            if not m.isfile():
                                continue
                            name = m.name.rsplit("/", 1)[-1]
                            if not name.endswith(".webp"):
                                continue
                            try:
                                iid = int(name[:-5])
                            except ValueError:
                                continue
                            if iid not in want:
                                continue
                            bucket, rating = want[iid]
                            f = tf.extractfile(m)
                            if f is None:
                                continue
                            img = self._decode_img(f.read())
                            if img is None:
                                continue
                            caption = self.index.caption(iid)
                            if caption is None:
                                continue
                            yield {"image": img, "caption": caption,
                                   "bucket": bucket, "source": src, "id": iid}
                except Exception as e:  # noqa: BLE001
                    print(f"[live-stream] {src}/{shard} failed: {type(e).__name__}: {str(e)[:100]}")

    def _essence_samples(self):
        """Yield NL samples directly from essence tar triples -- no index file needed."""
        for shard in range(48):
            url = self._essence_shard_url(shard)
            try:
                with tarfile.open(fileobj=self._get_stream(url), mode="r|") as tf:
                    pending: dict[str, dict] = {}
                    for m in tf:
                        if not m.isfile():
                            continue
                        name = m.name.rsplit("/", 1)[-1]
                        stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
                        ext = ext.lower()
                        if ext in ("png", "jpg", "jpeg", "webp"):
                            f = tf.extractfile(m)
                            pending.setdefault(stem, {})["img"] = f.read() if f else None
                        elif ext == "json":
                            f = tf.extractfile(m)
                            if f:
                                import json as _json
                                try:
                                    pending.setdefault(stem, {})["json"] = _json.loads(
                                        f.read().decode("utf-8", "ignore"))
                                except Exception:
                                    pass
                        elif ext == "txt":
                            f = tf.extractfile(m)
                            pending.setdefault(stem, {})["txt"] = (
                                f.read().decode("utf-8", "ignore") if f else None)
                        # once a triple is complete, emit it
                        d = pending.get(stem)
                        if d and d.get("img") is not None and (d.get("json") or d.get("txt")):
                            pending.pop(stem)
                            j = d.get("json") or {}
                            raw_tags = j.get("tags") or ""
                            if has_minor_tag(raw_tags.split() if isinstance(raw_tags, str) else raw_tags):
                                continue
                            cap = (j.get("caption") or d.get("txt") or "").strip()
                            if not cap:
                                cap = tags_to_caption(raw_tags, j.get("rating"))
                            img = self._decode_img(d["img"])
                            if img is None:
                                continue
                            is_e621 = (j.get("source") or "").lower() == "e621"
                            pool = "booru-essence-2026-e621" if is_e621 else "booru-essence-2026"
                            yield {"image": img, "caption": cap, "bucket": "sfw",
                                   "source": pool, "id": stem, "rating": j.get("rating")}
            except Exception as e:  # noqa: BLE001
                print(f"[live-stream] essence/{shard} failed: {type(e).__name__}: {str(e)[:100]}")

    # ------------------------------------------------------------------
    def __iter__(self):
        self.start()
        nl_ratio = self.nl_ratio if self.include_essence else 0.0
        nl_e621_ratio = self.nl_e621_ratio
        nl_available = nl_ratio > 0 and self.include_essence

        sample_index = 0
        nl_index = 0

        def _nl_due(k):
            return int((k + 1) * nl_ratio) > int(k * nl_ratio)

        def _e621_due(j):
            return nl_e621_ratio > 0 and int((j + 1) * nl_e621_ratio) > int(j * nl_e621_ratio)

        essence_iter = self._essence_samples() if nl_available else iter(())
        essence_exhausted = not nl_available
        e621_buffer = []
        non_e621_buffer = []

        def _next_nl():
            """Next NL sample with strict e621 sub-ratio (buffers to reorder)."""
            nonlocal essence_exhausted, nl_index
            want_e621 = _e621_due(nl_index)
            if want_e621:
                while not e621_buffer and not essence_exhausted:
                    try:
                        s = next(essence_iter)
                    except StopIteration:
                        essence_exhausted = True
                        break
                    if s["source"] == "booru-essence-2026-e621":
                        e621_buffer.append(s)
                    else:
                        non_e621_buffer.append(s)
                if e621_buffer:
                    nl_index += 1
                    return e621_buffer.pop(0)
                # no e621 left -> fall back to non-e621 NL
                while not non_e621_buffer and not essence_exhausted:
                    try:
                        s = next(essence_iter)
                    except StopIteration:
                        essence_exhausted = True
                        break
                    if s["source"] == "booru-essence-2026-e621":
                        e621_buffer.append(s)
                    else:
                        non_e621_buffer.append(s)
                if non_e621_buffer:
                    nl_index += 1
                    return non_e621_buffer.pop(0)
                return None
            else:
                while not non_e621_buffer and not essence_exhausted:
                    try:
                        s = next(essence_iter)
                    except StopIteration:
                        essence_exhausted = True
                        break
                    if s["source"] == "booru-essence-2026-e621":
                        e621_buffer.append(s)
                    else:
                        non_e621_buffer.append(s)
                if non_e621_buffer:
                    nl_index += 1
                    return non_e621_buffer.pop(0)
                if e621_buffer:
                    nl_index += 1
                    return e621_buffer.pop(0)
                return None

        def _apply_res(sample):
            if not self.resolutions:
                return sample
            res = _random.choices(self.resolutions, weights=self.resolution_weights, k=1)[0] if self.resolution_weights                 else self._res_rng.choice(self.resolutions)
            # _resize_pil rounds down to multiples of 16
            img = _resize_pil(sample["image"], max_side=res, max_pixels=res * res, min_side=1)
            if img is not None:
                sample["image"] = img
            return sample

        for s in self._tag_samples():
            if self.max_steps and sample_index >= self.max_steps:
                return
            if nl_available and _nl_due(sample_index):
                nl = _next_nl()
                if nl is not None:
                    sample_index += 1
                    yield _apply_res(nl)
                    continue
            sample_index += 1
            yield _apply_res(s)
