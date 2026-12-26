"""Unit test: natural-language caption mixing ratio in BucketMixtureStream.

Builds REAL tar bytes in memory (webp for tag sources, png+md5 stems for essence)
with real images and captions, patches only the HTTP layer, and verifies that
nl_ratio=0.35 produces roughly 35% natural-language samples.
"""
from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402


def _make_image(size=(300, 300), fmt="WEBP") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 60, 200)).save(buf, fmt)
    return buf.getvalue()


def _tar_bytes(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def fake_streamer(monkeypatch):
    """Patch StreamingTarShards._HTTPStream to serve in-memory tars keyed by URL."""
    from yunhui_anime.data import streaming as st

    tars: dict[str, bytes] = {}

    class MemStream(io.RawIOBase):
        def __init__(self, url, session=None):
            self._buf = io.BytesIO(tars.get(url, b""))

        def readable(self):
            return True

        def read(self, n=-1):
            return self._buf.read(n)

    monkeypatch.setattr(st, "_HTTPStream", MemStream)
    return tars


def test_nl_ratio_mixing(fake_streamer, tmp_path):
    from yunhui_anime.data.mixture import BucketMixtureStream

    # tag-source shard 0: ids must satisfy id % 1000 == shard (0) -> use 0, 1000, 2000
    fake_streamer["https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar"] = \
        _tar_bytes([(f"{i}.webp", _make_image(fmt="WEBP")) for i in (0, 1000, 2000)])
    # essence shard 0: md5 stems (png) -- shared by both NL pools in this test
    fake_streamer["https://hf-mirror.com/datasets/RicemanT/booru-essence-2026-tars/resolve/main/train-000000.tar"] = \
        _tar_bytes([(f"nl_{i}.png", _make_image(fmt="PNG")) for i in range(3)])

    ds = BucketMixtureStream(tmp_path, sfw_target=0, nsfw_target=0,
                             max_side=512, max_pixels=512 * 512,
                             seed=7, nl_ratio=0.35, nl_e621_ratio=0.0,
                             shard_queue=[("danbooru2026", 0), ("booru-essence-2026", 0)] * 30)
    ds._selection = {
        "danbooru2026": {i: ("sfw", f"tag caption {i}") for i in (0, 1000, 2000)},
        "booru-essence-2026": {f"nl_{i}": ("sfw", f"natural language caption {i}") for i in range(3)},
    }

    nl = tag = 0
    for sample in ds:
        if sample["source"] == "booru-essence-2026":
            nl += 1
        else:
            tag += 1
        assert sample["image"].mode == "RGB"
    total = nl + tag
    assert total > 0, "no samples yielded"
    ratio = nl / total
    print(f"\n[NL ratio] nl={nl} tag={tag} ratio={ratio:.2f} (target 0.35)")
    assert 0.15 <= ratio <= 0.60, f"ratio {ratio:.2f} far from target 0.35"


def test_nl_e621_sub_ratio(fake_streamer, tmp_path):
    """Within the NL pool, e621 content is drawn at nl_e621_ratio (default 0.15)."""
    from yunhui_anime.data.mixture import BucketMixtureStream

    fake_streamer["https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar"] = \
        _tar_bytes([(f"{i}.webp", _make_image(fmt="WEBP")) for i in (0, 1000, 2000)])
    fake_streamer["https://hf-mirror.com/datasets/RicemanT/booru-essence-2026-tars/resolve/main/train-000000.tar"] = \
        _tar_bytes([(f"nl_{i}.png", _make_image(fmt="PNG")) for i in range(3)])

    # queue visits only the danbooru-NL shard; e621 samples appear solely through
    # the nl_e621_ratio substitution inside the NL branch
    ds = BucketMixtureStream(tmp_path, sfw_target=0, nsfw_target=0,
                             max_side=512, max_pixels=512 * 512,
                             seed=3, nl_ratio=1.0, nl_e621_ratio=0.15,
                             shard_queue=[("booru-essence-2026", 0)] * 60)
    ds._selection = {
        "danbooru2026": {i: ("sfw", f"tag caption {i}") for i in (0, 1000, 2000)},
        "booru-essence-2026": {f"nl_{i}": ("sfw", f"danbooru NL {i}") for i in range(3)},
        "booru-essence-2026-e621": {f"nl_{i}": ("sfw", f"e621 NL {i}") for i in range(3)},
    }

    counts = {"booru-essence-2026": 0, "booru-essence-2026-e621": 0}
    for sample in ds:
        counts[sample["source"]] += 1
    total = sum(counts.values())
    assert total > 0
    e621_ratio = counts["booru-essence-2026-e621"] / total
    print(f"\n[NL e621] {counts} e621_ratio={e621_ratio:.2f} (target 0.15)")
    assert 0.03 <= e621_ratio <= 0.40, f"e621 ratio {e621_ratio:.2f} far from 0.15"


def test_nl_ratio_zero_disables_essence(fake_streamer, tmp_path):
    from yunhui_anime.data.mixture import BucketMixtureStream

    fake_streamer["https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar"] = \
        _tar_bytes([(f"{i}.webp", _make_image(fmt="WEBP")) for i in (0, 1000, 2000)])

    ds = BucketMixtureStream(tmp_path, sfw_target=0, nsfw_target=0,
                             max_side=512, max_pixels=512 * 512,
                             seed=1, nl_ratio=0.0,
                             shard_queue=[("danbooru2026", 0)] * 5)
    ds._selection = {
        "danbooru2026": {i: ("sfw", f"tag caption {i}") for i in (0, 1000, 2000)},
        "booru-essence-2026": {f"nl_{i}": ("sfw", "natural") for i in range(3)},
    }
    sources = {s["source"] for s in ds}
    assert sources == {"danbooru2026"}, f"essence leaked in with nl_ratio=0: {sources}"
