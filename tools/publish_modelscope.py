"""Publish an exported YunHui-anime model (safetensors / gguf / json) to ModelScope.

Usage:
  export MODELSCOPE_TOKEN=ms_xxx
  python tools/publish_modelscope.py \
      --repo huangzr/YunHui-anime \
      --dir out/exports/v0.1 \
      --files YunHui-anime-v0.1.safetensors YunHui-anime-v0.1.json YunHui-anime-v0.1-Q8_0.gguf

If --files is omitted, uploads every .safetensors/.gguf/.json in --dir.
Files land at the repo root under `models/` (path_in_repo="models/<filename>").
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yunhui_anime.train.modelscope_store import ModelScopeStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="ModelScope model repo id, e.g. user/YunHui-anime")
    ap.add_argument("--dir", required=True, help="directory containing exported files")
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--endpoint", default=os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn"))
    ap.add_argument("--visibility", default="private", choices=["private", "public"])
    args = ap.parse_args()

    store = ModelScopeStore(args.repo, token=args.token or os.environ.get("MODELSCOPE_TOKEN"),
                            endpoint=args.endpoint, visibility=args.visibility)
    store.ensure_repo()
    folder = Path(args.dir)
    files = args.files or [p.name for p in sorted(folder.iterdir())
                           if p.is_file() and p.suffix.lower() in (".safetensors", ".gguf", ".json")]
    if not files:
        raise SystemExit(f"no export files found in {folder}")
    for name in files:
        p = folder / name
        if not p.exists():
            raise SystemExit(f"missing file: {p}")
        print(f"[publish] uploading {p.name} -> {args.repo}/models/{p.name}", flush=True)
        store.upload_file(p, f"models/{p.name}", commit_message=f"publish {p.name}")
    print(f"[publish] done: https://modelscope.cn/models/{args.repo}")


if __name__ == "__main__":
    main()
