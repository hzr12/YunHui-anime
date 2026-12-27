"""SQLite index for YunHui-anime: id -> rating / caption per bucket (SFW / NSFW).

Built once from the official metadata parquet over HTTP Range (no full download):

    from yunhui_anime.data.index import build_index
    build_index("out/index", limits={"sfw": 3_000_000, "nsfw": 2_500_000})

Policy (user, 2026-12-26):
  * SFW bucket   = danbooru general+sensitive, gelbooru general+sensitive
  * NSFW bucket  = danbooru questionable+explicit, gelbooru questionable+explicit
  * NSFW bucket: NO quality / aesthetic / tag restriction at all.
  * The ONLY exclusion anywhere is the legal floor: tags indicating sexualised
    minors (loli/shota/child/underage/...), see registry.MINOR_TAG_BLOCKLIST.
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

from .registry import has_minor_tag
from .streaming import DANBOORU_REPO, GELBOORU_REPO, HTTPRangeFile, MIRROR

def _dan_url() -> str:
    if os.environ.get("DATA_SOURCE", "hf").lower() == "modelscope":
        return (f"{os.environ.get('MODELSCOPE_ENDPOINT', 'https://modelscope.cn')}"
                f"/api/v1/datasets/mirror013/danbooru2026/repo"
                f"?Revision=master&FilePath=metadata/posts-snapshot.parquet")
    return f"{MIRROR}/datasets/{DANBOORU_REPO}/resolve/main/metadata/posts-snapshot.parquet"


def _gel_url() -> str:
    return f"{MIRROR}/datasets/{GELBOORU_REPO}/resolve/main/metadata/posts.parquet"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER NOT NULL,
    source TEXT NOT NULL,
    bucket TEXT NOT NULL,
    rating TEXT,
    caption TEXT,
    PRIMARY KEY (source, id)
);
CREATE INDEX IF NOT EXISTS idx_bucket_source_id ON entries(bucket, source, id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _bucket(r):
    r = (r or "").strip().lower()
    if r in ("g", "general", "s", "sensitive"):
        return "sfw"
    if r in ("q", "questionable", "e", "explicit"):
        return "nsfw"
    return None


def _caption_from_tags(tags, rating):
    from .captions import tags_to_caption
    return tags_to_caption(tags, rating)


def connect(db_path: str | os.PathLike) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def build_index(out_dir: str | os.PathLike, limits: dict | None = None,
                sources=("danbooru2026", "gelbooru2026"), db_name: str = "index.sqlite",
                progress: bool = True) -> dict:
    """Scan metadata parquet and fill the SQLite index.  Returns counts per bucket.

    limits: e.g. {"sfw": 3_000_000, "nsfw": 2_500_000}.  Sources are processed in
    order (danbooru2026 first), so NSFW fills danbooru's 2.38M then gelbooru.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / db_name
    con = connect(db)
    con.executescript(_SCHEMA)
    limits = limits or {"sfw": 3_000_000, "nsfw": 2_500_000}
    counts = {"sfw": 0, "nsfw": 0}
    blocked = {"sfw": 0, "nsfw": 0}
    for src in sources:
        if src == "danbooru2026":
            url, idcol = _dan_url(), "id"
        elif src == "gelbooru2026":
            url, idcol = _gel_url(), "image_id"
        else:
            raise ValueError(f"unknown source {src}")
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(HTTPRangeFile(url))
        t0 = time.time()
        for i in range(pf.metadata.num_row_groups):
            if all(counts[b] >= limits.get(b, 10**18) for b in ("sfw", "nsfw")):
                break
            tbl = pf.read_row_group(i, columns=[idcol, "rating", "tag_string"] if src == "danbooru2026"
                                    else [idcol, "extra.rating", "extra.tags"])
            rows = tbl.to_pylist()
            batch = []
            for row in rows:
                if src == "danbooru2026":
                    iid, rating, tags = row[idcol], row.get("rating"), row.get("tag_string") or ""
                    tags = tags.split() if isinstance(tags, str) else (tags or [])
                else:
                    extra = row.get("extra") or {}
                    iid, rating, tags = row[idcol], extra.get("rating"), extra.get("tags") or []
                b = _bucket(rating)
                if b is None:
                    continue
                if has_minor_tag(tags):
                    blocked[b] += 1
                    continue
                if counts[b] >= limits.get(b, 10**18):
                    continue
                batch.append((int(iid), src, b, rating, _caption_from_tags(tags, rating)))
                counts[b] += 1
            if batch:
                con.executemany("INSERT OR REPLACE INTO entries(id,source,bucket,rating,caption) "
                                "VALUES (?,?,?,?,?)", batch)
                con.commit()
            if progress and i % 5 == 0:
                print(f"[index] {src} rg {i}/{pf.metadata.num_row_groups} "
                      f"counts={counts} blocked={blocked} elapsed={time.time()-t0:.0f}s", flush=True)
    con.execute("INSERT OR REPLACE INTO meta VALUES ('counts', ?)", (str(counts),))
    con.execute("INSERT OR REPLACE INTO meta VALUES ('blocked', ?)", (str(blocked),))
    con.commit()
    con.close()
    return {"counts": counts, "blocked": blocked}


def select_ids(db_path: str | os.PathLike, bucket: str, n: int,
               source_order=("danbooru2026", "gelbooru2026")) -> list[tuple[int, str, str]]:
    """Deterministic id selection: by source order then ascending id. Returns (id, source, caption)."""
    con = sqlite3.connect(str(db_path))
    out = []
    remaining = n
    for src in source_order:
        if remaining <= 0:
            break
        rows = con.execute(
            "SELECT id, caption FROM entries WHERE bucket=? AND source=? ORDER BY id LIMIT ?",
            (bucket, src, remaining)).fetchall()
        for iid, cap in rows:
            out.append((int(iid), src, cap))
        remaining -= len(rows)
    con.close()
    return out


def build_essence_index_direct(out_dir: str | os.PathLike, max_images: int = 20000,
                               max_shards: int = 48, db_name: str = "index_essence.sqlite"):
    """Stream essence-2026 tar shards; collect (md5, rating, caption) triples."""
    import io as _io, tarfile as _tf, json as _json
    from .streaming import StreamingTarShards
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / db_name
    con = connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS entries(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "md5 TEXT, source TEXT, bucket TEXT, rating TEXT, caption TEXT)")
    streamer = StreamingTarShards()
    n = 0
    for shard in range(max_shards):
        if n >= max_images:
            break
        url = streamer.shard_url("booru-essence-2026", shard)
        try:
            from .streaming import _HTTPStream
            stream = _HTTPStream(url, streamer.s)
            with _tf.open(fileobj=stream, mode="r|") as tf:
                pending_img = None
                for m in tf:
                    if not m.isfile():
                        continue
                    name = m.name
                    if name.endswith(".png") or name.endswith(".jpg") or name.endswith(".jpeg"):
                        # image member: we only need md5 + rating later from json
                        pending_img = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                        f = tf.extractfile(m)
                        if f is not None:
                            f.read()  # skip image bytes
                    elif name.endswith(".json"):
                        f = tf.extractfile(m)
                        if f is None:
                            continue
                        j = _json.loads(f.read().decode("utf-8", "ignore"))
                        md5 = j.get("md5") or pending_img
                        con.execute("INSERT INTO entries(md5,source,bucket,rating,caption) "
                                    "VALUES (?,?,?,?,?)",
                                    (md5, j.get("source", "danbooru"), j.get("caption_bucket"),
                                     j.get("rating"), j.get("caption") or j.get("tags")))
                        n += 1
                        if n >= max_images:
                            break
                    elif name.endswith(".txt"):
                        f = tf.extractfile(m)
                        if f is not None:
                            f.read()  # caption already in json
                con.commit()
        except Exception as e:
            print(f"[essence] shard {shard} failed: {type(e).__name__}: {str(e)[:100]}")
            continue
    con.commit(); con.close()
    return {"images": n}


def caption_lookup(db_path):
    con = sqlite3.connect(str(db_path))

    def get(src, iid):
        r = con.execute("SELECT caption FROM entries WHERE source=? AND id=?", (src, iid)).fetchone()
        return r[0] if r else None

    return get, con
