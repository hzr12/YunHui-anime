"""云机 / 本机 下载带宽实测：只下真实训练分片的一小段（Range），边收边丢，不落盘.

用法（在**实际训练的云机**上跑，最好和训练同时间段）:
    python tools/bandwidth_test.py                 # 默认每个源 10 秒、单连接
    python tools/bandwidth_test.py --duration 15
    python tools/bandwidth_test.py --only hf_danbooru --duration 20
    python tools/bandwidth_test.py --concurrency 4 --duration 15   # 4 条并发连接合计带宽
    python tools/bandwidth_test.py --save-disk 4   # 额外测：把 4GB 写进 /tmp 的磁盘速度（先确认空间）

只依赖标准库（urllib）。原理：对真实的 danbooru2026/gelbooru2026 tar 发 Range 请求，
只读前 N MB，丢弃数据，用 time.monotonic 计时。
Hugging Face 公开数据集的下载会 302 到 CDN（us.aws.cdn.hf.co / cas-bridge.xethub.hf.co），
脚本跟随重定向，所以测到的是真正训练时走的 CDN，而不是 huggingface.co 首页。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import urllib.request

# 云机上 huggingface.co 访问不通（2026-12-26 用户确认），所以默认测 hf-mirror.com 的源。
# 想测官方源可以显式 --only hf_danbooru,hf_gelbooru（预计超时）。
HF_MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
HF = "https://huggingface.co/datasets"
URLS = {
    # 真实训练分片（danbooru2026 为 3.6GB tar；gelbooru2026 为 1.06GB tar）
    "mirror_danbooru": f"{HF_MIRROR}/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar",
    "mirror_gelbooru": f"{HF_MIRROR}/datasets/nyanko-devs/gelbooru2026/resolve/main/original/data-0000.tar",
    "mirror_gelbooru2": f"{HF_MIRROR}/datasets/nyanko-devs/gelbooru2026/resolve/main/original/data-0001.tar",
    "mirror_danbooru_sfw": f"{HF_MIRROR}/datasets/deepghs/danbooru2024-sfw/resolve/main/images/0000.tar",
    "modelscope": "https://www.modelscope.cn/api/v1/datasets/leafmoone/webdataset_danbooru_v3/repo?Revision=master&FilePath=danbooru/2024_nl/t0001-001.tar",
    # 官方源（云机上通常不通；仅当你的机器能直连时用）
    "hf_danbooru": f"{HF}/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar",
    "hf_gelbooru": f"{HF}/nyanko-devs/gelbooru2026/resolve/main/original/data-0000.tar",
}
DEFAULT_SOURCES = ["mirror_danbooru", "mirror_gelbooru", "mirror_gelbooru2", "modelscope"]
# 旧版脚本里的名字（2026-12-26 之前）做个别名，防止照旧命令跑时 KeyError
ALIASES = {"hf_mirror": "mirror_danbooru", "mirror": "mirror_danbooru"}
# 整库体积（来自 2026-12-25 文件树统计）：danbooru2026 + gelbooru2026 图 tar 合计约 4.53 TB。
# 用 4.53e12 字节做"整库拉一遍要多久"的估算，不必逐 tar 相加。
LIB_BYTES = 4.53e12


def fmt(n: float) -> str:
    return f"{n/1e9:.2f} GB"


def _opener(bypass_proxy: bool):
    """bypass_proxy=True: 不走 http(s)_proxy 环境变量（国内镜像用代理常常 503 Tunnel）。"""
    if bypass_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def fetch(url: str, offset: int, limit_bytes: int, duration: float, timeout: float = 20.0,
          bypass_proxy: bool = True) -> dict:
    """一次流式下载：最多 limit_bytes 或 duration 秒，丢弃数据。返回统计。"""
    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes={offset}-{offset + limit_bytes - 1}", "User-Agent": "YunHui-bandwidth-test/1.0"},
    )
    t0 = time.monotonic()
    ttfb = None
    n = 0
    chunks = 0
    status = None
    final_url = None
    try:
        with _opener(bypass_proxy).open(req, timeout=timeout) as r:
            status = r.status
            final_url = r.geturl()
            while True:
                buf = r.read(256 * 1024)
                if not buf:
                    break
                if ttfb is None:
                    ttfb = time.monotonic() - t0
                n += len(buf)
                chunks += 1
                if time.monotonic() - t0 >= duration or n >= limit_bytes:
                    break
    except Exception as e:  # 网络错误要记录、不要吞掉结果
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "bytes": n, "secs": time.monotonic() - t0}
    secs = time.monotonic() - t0
    return {
        "ok": True, "bytes": n, "secs": secs, "sps": n / secs, "ttfb": ttfb,
        "status": status, "final_url": final_url, "chunks": chunks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=10.0, help="每个源最多跑多少秒")
    ap.add_argument("--limit-mb", type=float, default=500.0, help="每个源最多下多少 MB（保护有限流量）")
    ap.add_argument("--only", default=None, help="逗号分隔: mirror_danbooru,mirror_gelbooru,mirror_gelbooru2,mirror_danbooru_sfw,modelscope(默认)+hf_danbooru,hf_gelbooru(官方,云机通常不通)")
    ap.add_argument("--concurrency", type=int, default=1, help="并发连接数（每个连接不同 byte offset）")
    ap.add_argument("--save-disk", type=float, default=0.0, help="额外测磁盘写速度（GB，写到 /tmp 或 --disk-dir）")
    ap.add_argument("--disk-dir", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--timeout", type=float, default=20.0, help="单连接连接/读取超时秒（默认 20，别卡 60 秒）")
    ap.add_argument("--use-proxy", action="store_true", help="沿用 http(s)_proxy 环境变量；默认绕过（代理走隧道常 503）")
    args = ap.parse_args()

    requested = DEFAULT_SOURCES if not args.only else [x.strip() for x in args.only.split(",") if x.strip()]
    names = [ALIASES.get(n, n) for n in requested]
    unknown = [n for n in names if n not in URLS]
    if unknown:
        print(f"未知源: {unknown}\n可用源: {', '.join(URLS)}\n（别名: {ALIASES}）\n跳过未知源，继续跑其余…\n")
        names = [n for n in names if n in URLS]
    limit_bytes = int(args.limit_mb * 1e6)
    report = {"duration": args.duration, "concurrency": args.concurrency,
              "requested": requested, "resolved": names, "sources": {}}

    envproxy = {k: v for k, v in os.environ.items() if k.lower() in ("http_proxy", "https_proxy", "all_proxy")}
    print(f"时长上限 {args.duration:.0f}s / 源, 每连接字节上限 {args.limit_mb:.0f} MB, 并发 {args.concurrency}, "
          f"超时 {args.timeout:.0f}s, 代理={'使用 env proxy' if args.use_proxy else '绕过(默认)'}")
    if envproxy and not args.use_proxy:
        print(f"  环境里有 proxy 变量 {list(envproxy)} -> 已忽略；要测代理路径加 --use-proxy")
    print(f"  源: {', '.join(names)}\n")
    for name in names:
        url = URLS[name]
        results = [None] * args.concurrency
        def worker(i: int) -> None:
            # 每个并发连接从一个不同 offset 开始（同一 tar 内分散），避免都挤在同一段
            results[i] = fetch(url, offset=i * 256 * 1024 * 1024, limit_bytes=limit_bytes,
                               duration=args.duration, timeout=args.timeout, bypass_proxy=not args.use_proxy)
        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.concurrency)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=args.duration + 90)
        wall = time.monotonic() - t0
        ok = [r for r in results if r and r.get("ok")]
        total = sum(r["bytes"] for r in ok)
        agg_sps = total / wall
        report["sources"][name] = {"url": url, "wall_secs": wall, "bytes": total, "aggregate_sps": agg_sps, "runs": results}
        if not ok:
            print(f"[{name}]  FAILED: {results}")
            err = str(results[0].get("error", "")) if results and results[0] else ""
            if "Tunnel connection failed" in err or "ProxyError" in err:
                print("           提示：Tunnel 503 是 http(s)_proxy 环境变量把请求走了代理隧道；默认脚本已绕过代理，"
                      "还失败就试 `unset http_proxy https_proxy all_proxy` 或换出口。")
            if "timed out" in err.lower() or "TimeoutError" in err:
                print("           提示：是连接超时（很可能源不可达）。国内云机 huggingface.co 不通是预期；"
                      "换 --only mirror_danbooru 等镜像源。")
            print()
            continue
        ttfb = min(r["ttfb"] for r in ok) if ok[0].get("ttfb") else None
        print(f"[{name}]  {fmt(total)} in {wall:.1f}s -> {agg_sps/1e6:.1f} MB/s (={agg_sps*8/1e6:.0f} Mbps), "
              f"TTFB≈{ttfb*1000:.0f}ms, status={ok[0]['status']}, final host={ok[0]['final_url'].split('/')[2] if ok[0].get('final_url') else '?'}")
        print(f"          每个连接: " + ", ".join(f"{r['bytes']/1e6:.0f}MB/{r['secs']:.1f}s={r['sps']/1e6:.1f}MB/s" for r in results if r and r.get("ok")))
        # 按 4.53 TB 估算整库拉一遍的时间
        print(f"          若整库 4.53TB 都以此速率: {LIB_BYTES / agg_sps / 3600:.1f} 小时")
        print()

    # 磁盘写速度
    if args.save_disk > 0:
        path = os.path.join(args.disk_dir, "hzr_bw_test.tmp")
        free = shutil.disk_usage(args.disk_dir).free
        need = int(args.save_disk * 1e9)
        print(f"磁盘测试: 尝试写 {args.save_disk:.1f}GB 到 {path} (该目录剩余 {free/1e9:.1f}GB)")
        if free < need + 2e9:
            print("  -> 空间不足，跳过（别把 50GB 的盘写满）")
        else:
            try:
                buf = b"\0" * (8 * 1024 * 1024)
                t0 = time.monotonic()
                written = 0
                with open(path, "wb", buffering=0) as f:
                    while written < need:
                        f.write(buf)
                        written += len(buf)
                    f.flush()
                    os.fsync(f.fileno())
                secs = time.monotonic() - t0
                print(f"  -> {written/1e9:.2f}GB in {secs:.1f}s = {written/secs/1e9:.2f} GB/s")
                report["disk_write_gbs"] = written / secs / 1e9
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"JSON 已写: {args.json_out}")


if __name__ == "__main__":
    main()
