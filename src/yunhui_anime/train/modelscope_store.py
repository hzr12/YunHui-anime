"""ModelScope remote store for YunHui-anime checkpoints and exported model files.

Models are hosted on https://modelscope.cn (China-accessible, no gating issues,
token from https://modelscope.cn/my/myaccesstoken).

Layout:
  ckpts/ckpt-<step>/...   checkpoints (model+optimizer+ema+meta)
  ckpts/latest.json      published pointer to the newest verified checkpoint
  models/YunHui-anime-vX.safetensors (+ .json / .gguf)  published exports

Uses the official `modelscope` SDK (>=1.40); credentials come from
`MODELSCOPE_TOKEN` env var or `HubApi(token=...)`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .checkpoint import verify_checkpoint


class ModelScopeStore:
    def __init__(self, repo_id: str, token: str | None = None,
                 endpoint: str | None = None, visibility: str | int = "private"):
        self.repo_id = repo_id
        self.token = token or os.environ.get("MODELSCOPE_TOKEN")
        self.endpoint = endpoint or os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn")
        self.visibility = visibility

    def _api(self):
        from modelscope.hub.api import HubApi
        return HubApi(token=self.token, endpoint=self.endpoint)

    def ensure_repo(self):
        api = self._api()
        return api.create_repo(self.repo_id, repo_type="model",
                              visibility=self.visibility, exist_ok=True)

    def upload_folder(self, folder: str | os.PathLike, path_in_repo: str,
                      commit_message: str | None = None):
        """Upload a local directory into `path_in_repo` of the ModelScope model repo."""
        from modelscope_hub.api import HubApi as NewHubApi
        api = NewHubApi(token=self.token, endpoint=self.endpoint)
        return api.upload_folder(
            repo_id=self.repo_id, repo_type="model",
            folder_path=str(folder), path_in_repo=path_in_repo,
            commit_message=commit_message or f"upload {path_in_repo}",
            disable_tqdm=True,
        )

    def upload_file(self, local: str | os.PathLike, path_in_repo: str,
                    commit_message: str | None = None):
        from modelscope_hub.api import HubApi as NewHubApi
        api = NewHubApi(token=self.token, endpoint=self.endpoint)
        p = Path(local)
        obj = p.read_bytes() if p.exists() else local
        return api.upload_file(
            repo_id=self.repo_id, repo_type="model",
            path_or_fileobj=obj, path_in_repo=path_in_repo,
            commit_message=commit_message or f"upload {path_in_repo}",
        )

    def upload_ckpt(self, ckpt_dir: str | os.PathLike, step: int, retries: int = 3,
                    keep_remote: int = 2):
        """Verify, upload `ckpts/ckpt-<step>/`, publish `ckpts/latest.json`. Retries on error."""
        import time as _t
        ckpt_dir = Path(ckpt_dir)
        ok, bad = verify_checkpoint(ckpt_dir)
        if not ok:
            raise RuntimeError(f"checkpoint {ckpt_dir} failed verification: {bad[:5]}")
        last = None
        for attempt in range(retries + 1):
            try:
                self.ensure_repo()
                self.upload_folder(ckpt_dir, f"ckpts/ckpt-{step}",
                                   commit_message=f"checkpoint step {step}")
                self.upload_file(ckpt_dir / "meta.json", "ckpts/latest.json",
                                 commit_message=f"latest ckpt step {step}")
                return True
            except Exception as e:
                last = e
                print(f"[ModelScopeStore] upload attempt {attempt+1}/{retries+1} failed: "
                      f"{type(e).__name__}: {str(e)[:160]}", flush=True)
                if attempt < retries:
                    _t.sleep(5 * (attempt + 1))
        raise last  # type: ignore[misc]

    def read_latest(self, path: str = "ckpts/latest.json") -> dict | None:
        """Fetch `latest.json` text via the ModelScope repo file URL."""
        import requests, urllib3
        urllib3.disable_warnings()
        url = f"{self.endpoint}/api/v1/models/{self.repo_id}/repo?Revision=master&FilePath={path}"
        try:
            r = requests.get(url, headers=self._auth_headers(), timeout=30, verify=False)
            if r.status_code == 200:
                body = r.json()
                # ModelScope's /repo?FilePath= returns the raw file content directly;
                # handle the {"Code":200,"Data":...} envelope too for compatibility.
                if isinstance(body, dict) and "Code" in body and "Data" in body:
                    data = body["Data"]
                    if isinstance(data, str):
                        return json.loads(data)
                    if isinstance(data, dict):
                        return data.get("content") or data
                if isinstance(body, str):
                    return json.loads(body)
                if isinstance(body, dict) and "step" in body:
                    return body
            print(f"[ModelScopeStore] read_latest HTTP {r.status_code}: {r.text[:120]}")
        except Exception as e:
            print(f"[ModelScopeStore] read_latest failed: {type(e).__name__}: {e}")
        return None

    def _auth_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def download_folder(self, path_in_repo: str, local_dir: str | os.PathLike) -> str:
        from modelscope import snapshot_download
        return snapshot_download(
            repo_id=self.repo_id, local_dir=str(local_dir),
            allow_patterns=[f"{path_in_repo}/*"],
            token=self.token, endpoint=self.endpoint,
        )

    def download_file(self, path_in_repo: str, local_dir: str | os.PathLike) -> str:
        from modelscope import snapshot_download
        return snapshot_download(
            repo_id=self.repo_id, local_dir=str(local_dir),
            allow_patterns=[path_in_repo],
            token=self.token, endpoint=self.endpoint,
        )
