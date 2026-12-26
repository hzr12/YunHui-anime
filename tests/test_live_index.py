"""Offline unit tests for zero-disk concurrent index + training stream."""
from __future__ import annotations

import io
import sys
import tarfile
import types
import warnings
from collections import Counter
from pathlib import Path

import pytest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402


def _img_bytes(fmt="WEBP", size=(300, 300)):
    b = io.BytesIO()
    Image.new("RGB", size, (100, 50, 150)).save(b, fmt)
    return b.getvalue()


def _tar_bytes(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_live_training_stream_strict_ratios():
    """Strict 35% NL / 15% e621-in-NL with zero disk and no prebuilt index."""
    from yunhui_anime.data import live_stream as ls

    tars = {
        ls.MIRROR + "/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar":
            _tar_bytes([(f"{i}.webp", _img_bytes()) for i in (0, 1000, 2000)]),
        ls.MIRROR + "/datasets/RicemanT/booru-essence-2026-tars/resolve/main/train-000000.tar":
            _tar_bytes([
                ("nl_0.png", _img_bytes("PNG")),
                ('nl_0.json', b'{"md5":"nl_0","source":"danbooru","rating":"sensitive","tags":"1girl, smile","caption":"A girl smiling."}'),
                ("e_0.png", _img_bytes("PNG")),
                ('e_0.json', b'{"md5":"e_0","source":"e621","rating":"explicit","tags":"anthro, fox","caption":"An anthro fox."}'),
            ]),
    }

    st = ls.LiveTrainingStream(sources=("danbooru2026",), nl_ratio=0.35,
                               nl_e621_ratio=0.15, include_essence=True,
                               max_side=256, max_pixels=256 * 256, max_steps=400)
    st._started = True  # no network index scan in offline test
    st.index._entries = {0: ("danbooru2026", "sfw", "g", 0),
                         1000: ("danbooru2026", "sfw", "s", 0),
                         2000: ("danbooru2026", "nsfw", "e", 0)}
    st.index._by_bucket = {"sfw": [0, 1000], "nsfw": [2000]}
    st.index._counts = {"sfw": 2, "nsfw": 1}
    st.index._ready.set()
    st.index.caption = lambda iid: f"best quality, tag caption {iid}"
    st._get_stream = lambda url: io.BytesIO(tars.get(url, b""))

    def tag0(self):
        src = self.sources[0]
        want = {i: (b, r) for i, b, r in self.index.entries_for_source_shard(src, 0)}
        with tarfile.open(fileobj=self._get_stream(self._tag_shard_url(src, 0)), mode="r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.rsplit("/", 1)[-1]
                if not name.endswith(".webp"):
                    continue
                iid = int(name[:-5])
                if iid not in want:
                    continue
                f = tf.extractfile(m)
                img = self._decode_img(f.read())
                if img is None:
                    continue
                cap = self.index.caption(iid)
                if cap is None:
                    continue
                yield {"image": img, "caption": cap, "bucket": want[iid][0],
                       "source": src, "id": iid}

    def tag_cycle(self):
        while True:
            yield from tag0(self)

    def ess_cycle(self):
        while True:
            yield from orig_ess()

    orig_ess = st._essence_samples
    st._tag_samples = types.MethodType(tag_cycle, st)
    st._essence_samples = types.MethodType(ess_cycle, st)

    samples = list(st)
    assert len(samples) == 400
    assert all(s["image"].mode == "RGB" and s["caption"] for s in samples)
    nl = sum(1 for s in samples if s["source"].startswith("booru-essence-2026"))
    e621 = sum(1 for s in samples if s["source"] == "booru-essence-2026-e621")
    assert nl == 140, f"expected 140 NL (35% of 400), got {nl}"
    assert e621 == 21, f"expected 21 e621 (15% of 140), got {e621}"
    assert all("best quality" in s["caption"] for s in samples
               if s["source"] == "danbooru2026")
    assert all("natural" not in s["caption"] or s["source"].startswith("booru-essence-2026")
               for s in samples)


def test_data_source_modelscope_routing():
    """DATA_SOURCE=modelscope routes danbooru2026 parquet+tar to ModelScope."""
    import os
    import importlib
    from yunhui_anime.data import live_index, live_stream

    old = os.environ.get("DATA_SOURCE")
    try:
        os.environ["DATA_SOURCE"] = "modelscope"
        importlib.reload(live_index)
        importlib.reload(live_stream)
        assert "modelscope.cn" in live_index.DAN_URL
        assert "mirror013/danbooru2026" in live_index.DAN_URL
        st = live_stream.LiveTrainingStream(sources=("danbooru2026",))
        assert "modelscope.cn" in st._tag_shard_url("danbooru2026", 0)
        assert "hf-mirror.com" in st._tag_shard_url("gelbooru2026", 0)
        assert "hf-mirror.com" in st._essence_shard_url(0)
    finally:
        if old is None:
            os.environ.pop("DATA_SOURCE", None)
        else:
            os.environ["DATA_SOURCE"] = old
        importlib.reload(live_index)
        importlib.reload(live_stream)
