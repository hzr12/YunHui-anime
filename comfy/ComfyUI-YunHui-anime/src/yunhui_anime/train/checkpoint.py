"""Checkpoint save / verify / resume (local + optional remote store).

Layout (one resume point, ~9.7 GB):
    ckpt-{step}/
      model.safetensors          trainable DiT+adapter (bf16)        3.21 GB
      optimizer_muon.safetensors Muon momentum                        3.21 GB
      optimizer_adamw.safetensors small AdamW m,v                    <1 MB
      ema.safetensors            EMA shadow bf16                     3.21 GB
      trainer_state.json         step/epoch/lr/rng/data_cursor/config_hash
      meta.json                  per-file sha256

Remote store: Hugging Face repo via HF_ENDPOINT (e.g. https://hf-mirror.com).
NOTE: hf-mirror does not proxy authenticated write APIs.  On mirror-only cloud
hosts use ModelScopeStore for checkpoint/model uploads instead (default backend
in scripts/train.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import torch


def sha256_file(path: str | os.PathLike, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_file_atomic(torch_state: dict, path: str | os.PathLike):
    from safetensors.torch import save_file
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(torch_state, str(tmp))
    os.replace(tmp, path)


def save_checkpoint(out_dir: str | os.PathLike, *, model_state: dict, step: int,
                    trainer_state: dict, optimizer_state: dict | None = None,
                    ema_state: dict | None = None, extra_meta: dict | None = None):
    """Write a self-contained resume point into `out_dir` and return its meta dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file_atomic(model_state, out_dir / "model.safetensors")

    if optimizer_state is not None:
        muon = optimizer_state.get("muon") or {}
        adamw = optimizer_state.get("adamw") or {}
        if muon:
            msd = {}
            for k, v in muon.get("state", {}).items():
                for sk, sv in v.items():
                    if torch.is_tensor(sv):
                        msd[f"{k}.{sk}"] = sv.detach().cpu()
            save_file_atomic(msd, out_dir / "optimizer_muon.safetensors")
        if adamw:
            asd = {}
            for k, v in adamw.get("state", {}).items():
                for sk, sv in v.items():
                    if torch.is_tensor(sv):
                        asd[f"{k}.{sk}"] = sv.detach().cpu()
            # torch>=2.12 AdamW requires state["step"] on every param; store it as a 1-elem tensor
            step_val = next((v.get("step") for v in adamw.get("state", {}).values() if "step" in v), None)
            if step_val is not None and "step" not in asd:
                asd["step"] = torch.tensor([float(step_val)], dtype=torch.float32)
            save_file_atomic(asd, out_dir / "optimizer_adamw.safetensors")
        # param_groups metadata (no tensors)
        pg = {"muon": [{"lr": g.get("lr"), "wd": g.get("weight_decay"), "momentum": g.get("momentum")}
                       for g in (muon.get("param_groups") or [])],
              "adamw": [{"lr": g.get("lr"), "wd": g.get("weight_decay")}
                        for g in (adamw.get("param_groups") or [])]}
        (out_dir / "optimizer_groups.json").write_text(json.dumps(pg, ensure_ascii=False), encoding="utf-8")
    if ema_state is not None:
        save_file_atomic(ema_state, out_dir / "ema.safetensors")

    (out_dir / "trainer_state.json").write_text(json.dumps(trainer_state, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    files = {}
    for p in sorted(out_dir.iterdir()):
        if p.name in ("meta.json", "meta.json.tmp"):
            continue
        if p.is_file():
            files[p.name] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    meta = {"step": int(step), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "files": files, "extra": extra_meta or {}}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def verify_checkpoint(ckpt_dir: str | os.PathLike) -> tuple[bool, list[str]]:
    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    bad = []
    for name, info in meta.get("files", {}).items():
        p = ckpt_dir / name
        if not p.exists():
            bad.append(f"missing {name}")
            continue
        if p.stat().st_size != info["size"]:
            bad.append(f"size mismatch {name}")
            continue
        if sha256_file(p) != info["sha256"]:
            bad.append(f"sha256 mismatch {name}")
    return (len(bad) == 0), bad


def load_model_state(ckpt_dir: str | os.PathLike):
    from safetensors.torch import load_file
    return load_file(str(Path(ckpt_dir) / "model.safetensors"))


def load_ema_state(ckpt_dir: str | os.PathLike):
    from safetensors.torch import load_file
    p = Path(ckpt_dir) / "ema.safetensors"
    return load_file(str(p)) if p.exists() else None


def load_trainer_state(ckpt_dir: str | os.PathLike) -> dict:
    return json.loads((Path(ckpt_dir) / "trainer_state.json").read_text(encoding="utf-8"))


class HubStore:
    """Remote store on a Hugging Face repo (upload/verify/list) via HF_ENDPOINT."""

    def __init__(self, repo_id: str, repo_type: str = "model", token: str | None = None,
                 endpoint: str | None = None, revision: str = "main",
                 upload_endpoint: str | None = None):
        self.repo_id = repo_id
        self.repo_type = repo_type
        self.token = token or os.environ.get("HF_TOKEN")
        self.endpoint = endpoint or os.environ.get("HF_ENDPOINT")
        # On cloud hosts that cannot reach huggingface.co, keep uploads on HF_ENDPOINT
        # too (typically hf-mirror).  Set HF_UPLOAD_ENDPOINT explicitly only if needed.
        self.upload_endpoint = upload_endpoint or os.environ.get("HF_UPLOAD_ENDPOINT") or self.endpoint
        self.revision = revision

    def _api(self):
        from huggingface_hub import HfApi
        return HfApi(endpoint=self.upload_endpoint, token=self.token)

    def _read_api(self):
        from huggingface_hub import HfApi
        return HfApi(endpoint=self.endpoint, token=self.token)

    def ensure_repo(self):
        api = self._api()
        api.create_repo(self.repo_id, repo_type=self.repo_type, private=True, exist_ok=True)

    def upload_folder(self, folder: str | os.PathLike, path_in_repo: str):
        api = self._api()
        api.upload_folder(folder_path=str(folder), path_in_repo=path_in_repo,
                          repo_id=self.repo_id, repo_type=self.repo_type,
                          commit_message=f"upload {path_in_repo}")

    def upload_file(self, local: str | os.PathLike, path_in_repo: str):
        self._api().upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                                repo_id=self.repo_id, repo_type=self.repo_type)

    def download_folder(self, path_in_repo: str, local_dir: str | os.PathLike):
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=self.repo_id, repo_type=self.repo_type,
                                 local_dir=str(local_dir), allow_patterns=[f"{path_in_repo}/*"],
                                 endpoint=self.endpoint, token=self.token)

    def download_file(self, path_in_repo: str, local_dir: str | os.PathLike):
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=self.repo_id, filename=path_in_repo, repo_type=self.repo_type,
                               local_dir=str(local_dir), endpoint=self.endpoint, token=self.token)

    def read_latest(self, path: str = "ckpts/latest.json") -> dict | None:
        try:
            from huggingface_hub import hf_hub_download
            # always fetch fresh latest.json (ignore any cached older copy)
            p = hf_hub_download(repo_id=self.repo_id, filename=path, repo_type=self.repo_type,
                                local_dir=self._tmp(), endpoint=self.endpoint, token=self.token,
                                force_download=True)
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[HubStore] read_latest failed: {type(e).__name__}: {e}")
            return None

    def upload_ckpt(self, ckpt_dir: str | os.PathLike, step: int, retries: int = 3,
                    keep_remote: int = 2):
        """Upload ckpt folder, publish latest.json, optionally prune old remote ckpt dirs.

        Remote layout: `ckpts/ckpt-<step>/...`, `ckpts/latest.json`.
        Returns True on success.  Retries transient network failures.
        """
        import time as _t
        ckpt_dir = Path(ckpt_dir)
        ok, bad = verify_checkpoint(ckpt_dir)
        if not ok:
            raise RuntimeError(f"checkpoint {ckpt_dir} failed verification: {bad[:5]}")
        last_err = None
        for attempt in range(retries + 1):
            try:
                self.upload_folder(ckpt_dir, f"ckpts/ckpt-{step}")
                self.upload_file(ckpt_dir / "meta.json", "ckpts/latest.json")
                return True
            except Exception as e:
                last_err = e
                print(f"[HubStore] upload attempt {attempt+1}/{retries+1} failed: "
                      f"{type(e).__name__}: {str(e)[:160]}", flush=True)
                if attempt < retries:
                    _t.sleep(5 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    def _tmp(self):
        d = os.environ.get("HZR_HUB_TMP", "out/hub_tmp")
        os.makedirs(d, exist_ok=True)
        return d
