"""Streaming dataset for YunHui-anime (hf-mirror, no full dataset download).

Data layout (verified 2026-12-25/26):
  * nyanko-devs/danbooru2026 : original/data-0000.tar ... data-0999.tar
        member names inside tar: "<id % 1000:04d>/<id>.webp"  (e.g. 0000/1000.webp)
        metadata: metadata/posts-snapshot.parquet (id, rating, tag_string, ...)
  * nyanko-devs/gelbooru2026 : original/data-0000.tar ... data-0999.tar
        member names: "<id % 1000:04d>/<id>.webp"
        metadata: metadata/posts.parquet (image_id, extra.rating, extra.tags, ...)

Approach:
  1) scan rating column via HTTP Range parquet reads; write id lists per bucket
     (SFW = general+sensitive, NSFW = questionable+explicit) as jsonl index
  2) stream tar shards sequentially (tarfile stream mode over the HTTP response);
     for each member whose id is in the bucket index, decode WebP, resize, yield

No full download; disk holds only small index files unless caller caches.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import time
import time as _time
from pathlib import Path

import requests

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
DANBOORU_REPO = "nyanko-devs/danbooru2026"
GELBOORU_REPO = "nyanko-devs/gelbooru2026"

# ModelScope mirrors (China-direct; verified 2026-12-26: Range reads + tar members OK)
MODELSCOPE = os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn").rstrip("/")
MS_DANBOORU2026 = "mirror013/danbooru2026"   # same 1000-tar layout + same metadata parquet
# resolve URL pattern: {MODELSCOPE}/api/v1/datasets/{repo}/repo?Revision=master&FilePath={path}


# ---------------------------------------------------------------------------
# 1. index: rating -> id list (HTTP Range parquet)
# ---------------------------------------------------------------------------


class HTTPRangeFile(io.RawIOBase):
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
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=self.timeout)
        if r.status_code not in (200, 206):
            raise IOError(f"GET range -> {r.status_code}")
        self.pos += len(r.content)
        return r.content


def _bucket(r):
    r = (r or "").strip().lower()
    if r in ("g", "general", "s", "sensitive"):
        return "sfw"
    if r in ("q", "questionable", "e", "explicit"):
        return "nsfw"
    return None


def build_index(out_dir: str | os.PathLike, sources=("danbooru2026", "gelbooru2026"),
                max_per_bucket: int | None = None, progress: bool = True) -> dict:
    """Scan rating columns via HTTP Range and write <bucket>.jsonl id lists."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"sfw": 0, "nsfw": 0}
    for src in sources:
        if src == "danbooru2026":
            url = f"{MIRROR}/datasets/{DANBOORU_REPO}/resolve/main/metadata/posts-snapshot.parquet"
        elif src == "gelbooru2026":
            url = f"{MIRROR}/datasets/{GELBOORU_REPO}/resolve/main/metadata/posts.parquet"
        else:
            raise ValueError(src)
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(HTTPRangeFile(url))
        col = "rating" if src == "danbooru2026" else "extra.rating"
        idcol = "id" if src == "danbooru2026" else "image_id"
        t0 = time.time()
        for i in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(i, columns=[idcol, col])
            ids = tbl.column(0).to_pylist()
            ratings = tbl.column(1).to_pylist()
            if src == "gelbooru2026":
                ratings = [r.get("rating") if isinstance(r, dict) else None for r in ratings]
            for _id, r in zip(ids, ratings):
                b = _bucket(r)
                if b is None:
                    continue
                if max_per_bucket is not None and counts[b] >= max_per_bucket:
                    continue
                with open(out_dir / f"{b}_{src}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": int(_id), "source": src, "rating": r}) + "\n")
                counts[b] += 1
            if progress and i % 10 == 0:
                print(f"[index] {src} rg {i}/{pf.metadata.num_row_groups} counts={counts} "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
    (out_dir / "index_counts.json").write_text(json.dumps(counts), encoding="utf-8")
    return counts


def load_index_ids(out_dir: str | os.PathLike, bucket: str, sources=("danbooru2026", "gelbooru2026")) -> dict:
    """Return {"<source>": {id: rating}} for a bucket."""
    out = {}
    for src in sources:
        p = Path(out_dir) / f"{bucket}_{src}.jsonl"
        d = {}
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    d[int(o["id"])] = o.get("rating")
        out[src] = d
    return out


# ---------------------------------------------------------------------------
# 2. streaming tar shard reader
# ---------------------------------------------------------------------------


class _HTTPStream(io.RawIOBase):
    """Sequential stream over an HTTP URL (no range needed; CDN supports it)."""

    def __init__(self, url, session, chunk=1 << 20):
        self.r = session.get(url, stream=True, timeout=120)
        self.r.raise_for_status()
        self.it = self.r.iter_content(chunk)
        self.buf = b""

    def readable(self):
        return True

    def read(self, n=-1):
        while True:
            if n is None or n < 0:
                out = [self.buf]
                self.buf = b""
                for c in self.it:
                    out.append(c)
                return b"".join(out)
            if len(self.buf) >= n:
                out, self.buf = self.buf[:n], self.buf[n:]
                return out
            try:
                self.buf += next(self.it)
            except StopIteration:
                out, self.buf = self.buf, b""
                return out

    def readable(self):  # noqa: F811
        return True


def _resize_pil(img, max_side=1024, max_pixels=1024 * 1024, min_side=256,
                min_side_align: int = 16):
    """Resize preserving aspect ratio; final H,W are multiples of 16 (VAE 8x * patch 2)."""
    from PIL import Image
    w, h = img.size
    if min(w, h) < min_side:
        return None
    s = min(1.0, max_side / max(w, h), (max_pixels / (w * h)) ** 0.5)
    if s < 1.0:
        w2, h2 = max(1, int(w * s)), max(1, int(h * s))
    else:
        w2, h2 = w, h
    # align down to multiple of 16 so latent(H/8) is divisible by patch_size=2
    w2 = max(min_side_align, (w2 // min_side_align) * min_side_align)
    h2 = max(min_side_align, (h2 // min_side_align) * min_side_align)
    w2 = min(w2, (max_side // min_side_align) * min_side_align)
    h2 = min(h2, (max_side // min_side_align) * min_side_align)
    if (w2, h2) != (w, h):
        img = img.resize((w2, h2), Image.LANCZOS)
    return img


# ModelScope mirror of danbooru2026 (same layout: original/data-XXXX.tar, 1000 shards)
MS_REPOS = {"danbooru2026": "mirror013/danbooru2026"}

# booru-essence-2026 (HF, cc-by-nc-sa-4.0; non-commercial use OK): 48 tar shards,
# each image + .json (md5/source/rating/caption_bucket/tags/caption) + .txt (natural caption)
ESSENCE_REPO = "RicemanT/booru-essence-2026-tars"


class StreamingTarShards:
    """Iterate over (source, shard, member_name, bytes) from tar shards.

    endpoint: "hf" (default, uses HF_ENDPOINT / hf-mirror) or "modelscope"
    (uses MODELSCOPE_ENDPOINT, verified Range reads + tar members).
    Memory stays small (tarfile streaming mode 'r|').
    """

    def __init__(self, session=None, base_url: str | None = None, endpoint: str | None = None):
        self.base = (base_url or MIRROR).rstrip("/")
        self.endpoint = (endpoint or os.environ.get("DATA_SOURCE", "hf")).lower()
        self.s = session or requests.Session()
        self.s.verify = False

    def shard_url(self, source: str, shard: int) -> str:
        if source in ("booru-essence-2026", "booru-essence-2026-e621"):
            return (f"{self.base}/datasets/{ESSENCE_REPO}/resolve/main/train-{shard:06d}.tar")
        if self.endpoint == "modelscope":
            repo_id = MS_REPOS.get(source)
            if not repo_id:
                raise ValueError(f"no ModelScope mirror for source {source!r}")
            path = f"original/data-{shard:04d}.tar"
            return f"{MODELSCOPE}/api/v1/datasets/{repo_id}/repo?Revision=master&FilePath={path}"
        repo = DANBOORU_REPO if source == "danbooru2026" else GELBOORU_REPO
        return f"{self.base}/datasets/{repo}/resolve/main/original/data-{shard:04d}.tar"

    def ms_shard_url(self, repo_id: str, shard: int) -> str:
        """ModelScope dataset raw-file URL (supports HTTP Range)."""
        path = f"original/data-{shard:04d}.tar"
        return f"{MODELSCOPE}/api/v1/datasets/{repo_id}/repo?Revision=master&FilePath={path}"

    def iter_shard(self, source: str, shard: int, want_ids: set | None = None, max_items: int = 0,
                   retries: int = 3):
        """Yield (id, webp_bytes).  `want_ids` is {id: rating}; None -> all.

        Retries the whole shard stream on network errors (SSL EOF seen on the CDN).
        """
        last = None
        for attempt in range(retries + 1):
            got = 0
            try:
                for item in self._iter_shard_once(source, shard, want_ids, max_items):
                    got += 1
                    yield item
                return
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[stream] {source}/{shard} attempt {attempt+1} failed after {got} items: "
                      f"{type(e).__name__}: {str(e)[:100]}", flush=True)
                if got:
                    # items already yielded: restarting would duplicate; caller dedupes by id
                    pass
                if attempt < retries:
                    time.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

    def _iter_shard_once(self, source: str, shard: int, want_ids: set | None = None, max_items: int = 0):
        url = self.shard_url(source, shard)
        stream = _HTTPStream(url, self.s)
        n = 0
        remaining = set(want_ids) if want_ids is not None else None
        with tarfile.open(fileobj=stream, mode="r|") as tf:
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
                if want_ids is not None and iid not in want_ids:
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                data = f.read()
                yield iid, data
                n += 1
                if remaining is not None:
                    remaining.discard(iid)
                    if not remaining:
                        break  # all wanted ids of this shard found: stop streaming early
                if max_items and n >= max_items:
                    break
