# 带宽怎么测（训练机下载吞吐）

> **访问现状（2026-12-26 用户确认）**：云机上 `huggingface.co` 访问不通，**只能用 `hf-mirror.com`**
> （官方源 `hf_danbooru/hf_gelbooru` 已从默认列表移出，只在能直连的机器上用 `--only` 显式测）。
> 本页/脚本的默认源现在是：`mirror_danbooru`、`mirror_gelbooru`、`mirror_gelbooru2`、
> `mirror_danbooru_sfw`（均 hf-mirror.com，可用 `HF_ENDPOINT` 环境变量改成别的镜像域名）、`modelscope`。
> 已验证：hf-mirror 对**非 gated**数据集的文件可用 Range 206 读（danbooru2026、danbooru2024-sfw 均通过）；
> 对 **gated** 数据集（如 deepghs/sankaku_full）返回 403 `GatedRepo`（“restricted and you are not in the
> authorized list”）→ gated 数据即使想用 hf-mirror 也拿不到，需要能在 huggingface.co 上接受条款的 token，
> 而云机连 huggingface.co 不通 → **当前云环境实际只能用非 gated 数据**（danbooru2026、gelbooru2026、
> danbooru2024-sfw、ModelScope 上的 leafmoone/webdataset_danbooru_v3 等）。

> 要测的是**训练机上、从数据真正所在的 CDN 拉文件**的速度，不是测你家宽带。
> 脚本已写好：`tools/bandwidth_test.py`（只用标准库 urllib；Range 读真实 tar 分片的开头几 MB，边收边丢、**不落盘**）。
> 报告 JSON 用 `--json-out` 保存。

## 1. 在云机上跑这个脚本（推荐，一次测 4 个来源）

```bash
cd /path/to/repo
python tools/bandwidth_test.py --duration 15 --limit-mb 500 --json-out bw_report.json
# 只测某一个镜像源：
python tools/bandwidth_test.py --only mirror_danbooru --duration 15
# 测 4 条并发连接合计带宽（判断单连接限速还是总带宽瓶颈）：
python tools/bandwidth_test.py --only mirror_danbooru --concurrency 4 --duration 15
# 顺便测磁盘写速度（先看命令里报的剩余空间，别写满 50GB 盘）：
python tools/bandwidth_test.py --only mirror_gelbooru --duration 10 --save-disk 2 --disk-dir /tmp
# （可选）换别的镜像域名，或显式测官方源：
HF_ENDPOINT=https://example-mirror.org python tools/bandwidth_test.py --only mirror_danbooru
python tools/bandwidth_test.py --only hf_danbooru,hf_gelbooru --duration 15   # 云机上会超时
```

它测的 URL（默认全是 hf-mirror.com 上的真实训练分片）：
- `mirror_danbooru`：`hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar`（3.62 GB tar）
- `mirror_gelbooru` / `mirror_gelbooru2`：`.../gelbooru2026/.../data-0000.tar`、`data-0001.tar`
- `mirror_danbooru_sfw`：`.../deepghs/danbooru2024-sfw/.../images/0000.tar`
- `modelscope`：`modelscope.cn` 的 leafmoone/webdataset_danbooru_v3 分片
- `hf_danbooru` / `hf_gelbooru`：官方 huggingface.co（云机上不通，只作对照）

hf-mirror 会把请求转到上游 CDN（脚本输出里的 `final host` 可能是 `cas-bridge.xethub.hf.co` 或 hf-mirror 自己的代理），
脚本跟随重定向，测得的是真正训练时走的路径。
输出示例：`[mirror_danbooru] 0.24 GB in 15.0s -> 16.0 MB/s（=128 Mbps），TTFB≈120ms`，并估算"4.53TB 整库以此速率要几小时"。

## 2. 不想跑脚本时的两条手测命令

```bash
# ① curl 直接测（-o /dev/null 丢弃，-L 跟重定向，--max-time 限时；Range 只取前 20MB）
#    云机上用 hf-mirror（官方 huggingface.co 不通）：
curl -L -r 0-20971519 -o /dev/null -w 'http=%{http_code} size=%{size_download} secs=%{time_total} speed=%{speed_download} B/s\n' \
  --max-time 30 'https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar'

# ② 官方测速（看机房出口量级）：下载 speedtest-cli 或直接
pip install speedtest-cli && speedtest-cli --simple
# 或： curl https://raw.githubusercontent.com/sivel/speedtest-cli/master/speedtest.py -o speedtest.py; python speedtest.py --simple
```

注意：`speedtest-cli` 测到的是就近公共测速节点，**不等于**到 Hugging Face / ModelScope CDN 的速度；
最终以 ①/脚本 的结果为准。OS/cgroup 层面看网卡：`cat /sys/class/net/*/speed`（通常是 10000，只说接口带宽，
不代表真正可用）。

## 3. 结果怎么读

| 实测 | 换算 | 训练含义 |
|---|---|---|
| 1 MB/s | 8 Mbps | 4.53TB 整库要 ~52.4 天 — 不可用 |
| 12.5 MB/s | 100 Mbps | 整库 ~100.7 h；256px 训练 38 img/s 刚好够（需 ~89 Mbps），512px/1024px 够用 |
| 25 MB/s | 200 Mbps | 整库 ~50 h；喂 86 img/s |
| 62.5 MB/s | 500 Mbps | 整库 ~20 h；喂 214 img/s |
| 125 MB/s | 1 Gbps | 整库 ~10 h；喂 428 img/s |

（按平均每张图 291,785 B 算；danbooru2026+gelbooru2026 的 15.5M 图共 4.53 TB。）

- **训练算力需求（A100 40G，30% MFU）**：256px≈38 img/s → 需要 **~89 Mbps**；512px≈9.5 img/s → **~22 Mbps**；
  1024px≈2.4 img/s → 仅 **~6 Mbps**。所以若只跑 512/1024px，带宽不是瓶颈；**256px 阶段 100Mbps 刚好卡在边缘**。
- **但**：50GB 盘不能存数据，每个 epoch 都要重新拉 4.53TB。即使算力只要 1024px 2.4 img/s，
  100Mbps 也意味着 1 个 epoch 仅下载就要 100 小时（而算力 75 天/epoch）——1024px 时算力是瓶颈，网络无所谓；
  256px 时两者都紧。**先看你的实际速率，再决定是提带宽还是接受"只训练子集/少 epoch"**。
- **看三个数字**：①单连接 MB/s（决定单流速度）②TTFB 毫秒（延迟，自己发请求时影响不大）③`--concurrency 4` 时
  4 条合计是不是单条的 ~4 倍（是→单连接限速、可用多连接/多 worker 补；否→机房出口总带宽就这么多）。
- 建议：**在训练机上、与训练同一时段**测；跑 2–3 次看波动；不同源分别测（HF CDN vs ModelScope 可能差很多）。
- 仅测了下行；训练基本只需要下行（上传只有 checkpoint 偶尔 6–10GB）。

## 4. 记录到报告里

把 `bw_report.json` 或 curl 输出的三个数（MB/s、TTFB、并发倍数）贴到 `docs/BANDWIDTH_REPORT.md`，
再按 §2.5 的磁盘/内存预算决定：能否全量流式 20M 图，还是要缩小到子集/提高带宽。
