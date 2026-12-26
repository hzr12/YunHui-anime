# 带宽实测记录

## 2026-12-26 用户云机 curl 实测（hf-mirror.com，danbooru2026 data-0000.tar）

命令：

```bash
curl -L -r 0-20971519 -o /dev/null -w 'http=%{http_code} size=%{size_download} secs=%{time_total} speed=%{speed_download} B/s\n' \
  --max-time 30 'https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-0000.tar'
```

输出：

```
http=206 size=20971520 secs=4.159568 speed=5041754 B/s
```

解读：

| 指标 | 值 |
|---|---:|
| HTTP | 206（Range 生效，整 tar 3.617 GB） |
| 下载量 | 20,971,520 B = 20 MiB |
| 耗时 | 4.16 s（含重定向；平均速度） |
| 实测速度 | 5,041,754 B/s = **5.04 MB/s** = **4.81 MiB/s** = **40.3 Mbps** |
| 占比 | 约为 100 Mbps 链路的 40% |
| 单次样本量 | 只有 20 MB / 4.2 s → 短测，可能没跑到稳态；需长测复核 |

按 15.5M 图（danbooru2026+gelbooru2026）合计 4.53 TB、平均 291,785 B/图 换算：

| 项目 | 数值 |
|---|---:|
| 数据供给速率 | 5.04e6 / 291,785 = **17.3 img/s** |
| 整库 4.53TB 拉一遍 | 4.53e12 / 5.04e6 = 899,000 s ≈ **250 小时 ≈ 10.4 天** |

### 与训练算力需求对比（A100 40G，30% MFU，1.6B 可训练）

| 分辨率 | 算力所需 img/s | 数据所需 MB/s（Mbps） | 实测 5.04 MB/s 是所需的 | 谁先卡住 |
|---|---:|---:|---:|---|
| 256px | 38.1 | 11.1 MB/s（88.9 Mbps） | **0.45×（不够）** | **数据**（只能喂 17.3 img/s，算力吃 45%） |
| 512px | 9.5 | 2.78 MB/s（22.2 Mbps） | 1.82×（够） | 算力 |
| 1024px | 2.4 | 0.69 MB/s（5.6 Mbps） | 7.3×（够） | 算力 |

各阶段 1 epoch（15.5M 图）耗时：算力 256px 4.7 天（但受数据限速变 ~10.4 天）、512px 18.9 天、1024px 75.5 天。

### 结论 / 下一步

1. **S2 256px 阶段当前带宽不够**（缺 ~2.2×）：跑 256px 时会被下载卡住，吞吐从 38 img/s 降到 17.3 img/s，
   1 epoch 从 4.7 天变 ~10.4 天。512px/1024px 反而没问题。
2. 只有 20 MB 的短测，且只测了 hf-mirror；**先做长测 + 多源 + 并发**再下结论：
   ```bash
   python tools/bandwidth_test.py --only hf_danbooru,hf_gelbooru,hf_mirror,modelscope --duration 20 --limit-mb 200
   python tools/bandwidth_test.py --only hf_danbooru --concurrency 4 --duration 15
   ```
   - 若 `--concurrency 4` 合计 ≈ 4× 单条 → 是**单连接限速**，用多连接/多 worker 并行下载可补到 ~17 img/s×4 ≈ 69 img/s，够 256px；
     若并发没有提升 → 是**机房出口总带宽**只有 ~40 Mbps，只能加带宽或缩小训练子集。
   - 官方 `huggingface.co` 未测（用户测的是 hf-mirror）。两边都测一下，选快的。
3. 若带宽就这么多：
   - 256px 阶段切成**固定子集**（例如 3–5M 图）多 epoch，但仍每个 epoch 要重下（50GB 盘存不下），
     相当于每 epoch ~50 天窗口内数据流量只有 4.53TB / 250h；实际要按子集量算。
   - 或者直接从 512px 起步（带宽不是瓶颈），跳过 256px 预训练阶段；或提高带宽到 ~100 Mbps。
   - 任何情况下 50GB 盘都装不下全量数据，**纯流式下载**不变。

---

## 2026-12-26 第二台云机（AMD W7900D 那台，用户回复"这是AMD的"）同命令两次实测

```
run1: http=206 size=20971520 secs=1.186315 speed=17677868 B/s
run2: http=206 size=20971520 secs=1.205149 speed=17401599 B/s
```

（同一个 URL、同样 -r 0-20971519，hf-mirror.com 的 danbooru2026 data-0000.tar；主机名
`j-g5kyl7mpunqzmq64go223hnfo4`，工作目录 /workspace）

| 指标 | 运行 1 | 运行 2 | 平均 |
|---|---:|---:|---:|
| 速度 B/s | 17,677,868 | 17,401,599 | 17,539,734 |
| MB/s（十进制） | 17.68 | 17.40 | **17.54** |
| MiB/s | 16.86 | 16.60 | **16.73** |
| Mbps | 141.4 | 139.2 | **140.3** |
| 4.53TB 整库拉一遍（小时） | 71.2 | 72.3 | **71.7（≈3.0 天）** |
| 数据供给速率（img/s） | 60.6 | 59.6 | **60.1** |

两次很接近（差 1.6%），比 A100 那台（5.04 MB/s，40.3 Mbps，17.3 img/s）**快 3.48 倍**。

### 对比 A100 那台

| 主机 | 测速 | 4.53TB 整库 | 数据供给 | 256px 算力需求 38.1 img/s | 512px 9.5 | 1024px 2.4 |
|---|---:|---:|---:|---|---|---|
| A100 host（5.04 MB/s） | 40.3 Mbps | 250 h | 17.3 img/s | **0.45×（不够）** | 1.8× 够 | 7.3× 够 |
| AMD host（17.54 MB/s） | 140.3 Mbps | **71.7 h** | **60.1 img/s** | **1.58×（够）** | 6.3× 够 | 25× 够 |

→ **AMD 那台带宽完全够 256px 阶段的 A100 级算力**（256px 38.1 img/s 只需 11.1 MB/s，AMD 测得 17.54 MB/s）。
→ 若真按 W7900D 的算力（约 A100 的 1/3：256px ~12.9 img/s）算，需求只有 3.78 MB/s，AMD 带宽富余 4.6×。

### 除带宽外的差异（重要）

AMD 那台 GPUs 算力只有 A100 的 ~1/3，所以它是**算力瓶颈**，带宽反而富余；A100 那台是**带宽瓶颈**（至少 256px 阶段）。
按估算单 epoch（15.5M 图）：
- AMD/W7900D：256px 13.9 天、512px 55.6 天、1024px 222.2 天（算力；带宽不再限制）
- A100：256px 4.7 天（算力）/ 受带宽变 ~10.4 天；512px 18.9 天；1024px 75.5 天

### 仍建议做的一次性验证

两次 20MB 短测都只测单连接、只测 hf-mirror。再跑一次：
```bash
python tools/bandwidth_test.py --only mirror_danbooru,mirror_gelbooru,modelscope --duration 20 --limit-mb 200
python tools/bandwidth_test.py --only mirror_danbooru --concurrency 4 --duration 15
```
- 若 A100 那台并发 4 条合计≈4× → 单连接限速，多连接可补到 ~69 img/s > 38.1，256px 也够；
- 若没有提升 → 是机房出口限速，A100 那台 256px 阶段只能缩子集或直接 512px 起。
- **2026-12-26 用户确认：云机上 huggingface.co 访问不通**，只能走 hf-mirror.com；官方源不再作为对照 /
  训练来源（脚本默认源已改成 `mirror_*` + `modelscope`，官方源保留 `hf_danbooru/hf_gelbooru` 仅在能直连的机器上用）。
- 另：hf-mirror 对 **gated** 数据集返回 403 `GatedRepo`，所以 gated 源（deepghs/sankaku_full 等）在云机不可用；
  当前可用的是非 gated：danbooru2026 / gelbooru2026 / danbooru2024-sfw / alfredplpl-anime-cc0 / ModelScope 的
  leafmoone/webdataset_danbooru_v3。

---

## 2026-12-26 08:3x 第三台云机（host `j-p4gblzvjrqk2akpzk2tex753fq`，/workspace，新版脚本的镜像源）实测

用户先跑旧命令（`--only hf_danbooru,hf_gelbooru,hf_mirror,modelscope`）：
- `hf_danbooru`：**失败** `URLError: Tunnel connection failed: 503 Service Unavailable`（59.7 s）
- `hf_gelbooru`：**失败** 同一 503（0.01 s）
- 接着 `KeyError: 'hf_mirror'`（旧脚本里名字已改成 `mirror_danbooru`）→ 中断。
- **解读**：`Tunnel connection failed 503` 是环境变量 `http_proxy/https_proxy/all_proxy` 把请求送进了代理隧道；
  官方源不通另说，但 503 本身是代理造成的。**脚本已改为默认绕过代理**（`urllib` 用 `ProxyHandler({})`），
  加 `--use-proxy` 才走环境代理；同时加了 `hf_mirror` 别名、未知源不再抛异常。

随后用户用新名字跑（`--only mirror_danbooru,mirror_gelbooru,mirror_gelbooru2 --duration 20 --limit-mb 200`）：

| 源 | 下载量 | 耗时 | 速度 | TTFB | 4.53TB 整库 |
|---|---:|---:|---:|---:|---:|
| mirror_danbooru（danbooru2026 data-0000） | 200 MB | 4.3 s | **46.2 MB/s = 370 Mbps** | 1755 ms | 27.2 h |
| mirror_gelbooru（gelbooru2026 data-0000） | 200 MB | 4.3 s | **47.0 MB/s = 376 Mbps** | 1782 ms | 26.8 h |
| mirror_gelbooru2（gelbooru2026 data-0001） | 200 MB | 4.3 s | **46.5 MB/s = 372 Mbps** | 1731 ms | 27.1 h |

- 三次一致：**平均 46.57 MB/s ≈ 372 Mbps**，TTFB ≈ 1.75 s，全部 206 `cas-bridge.xethub.hf.co`。
- 注意：`--limit-mb 200` 管用的是**每次 200 MB 就停**，所以"20s"没跑满、4.3 s 就结束——**且这次受 200 MB 上限截断，
  不是持续速度**。46 MB/s 是高估上限还是稳态，要跑 `--limit-mb 3000 --duration 25` 复核；但按目前数据：
  - **3 台主机的镜像带宽记录**：A100 那台 5.04 MB/s（40 Mbps）→ 17.5 MB/s（140 Mbps）→ **46.6 MB/s（372 Mbps）**。
    （前两台只测了 20 MB；第三台 200 MB，更可信，但都被 `--limit-mb` 截断。）
  - **结论（按 46.6 MB/s）**：数据供给 **159.6 img/s**；整库 4.53TB **27.0 h ≈ 1.13 天**。
    - A100 40G 算力：256px 需 11.1 MB/s（38.1 img/s）→ **4.2× 富余**；512px 16.8×；1024px 67×。
    - W7900D（~1/3 算力）：256px 需 3.78 MB/s → 12.3×；512px 49×；1024px 197×。
    - **之前"A100 那台带宽不够 256px"的结论只适用于那台 5.04 MB/s 的机器**；这台 46.6 MB/s 的机器完全不是瓶颈。
  - 仍没有做并发测（`--concurrency 4`）；没有测 modelscope / mirror_danbooru_sfw / 官方源（用户此次只测了前 3 个）。
  - 这个 46 MB/s 可能只是单连接但被截断；建议复核：`python tools/bandwidth_test.py --only mirror_danbooru --limit-mb 3000 --duration 25`。

---

## 2026-12-26 08:3x A100 平台第二台（host `na9851db...task0-0`，/tmp/code）20 s 持续测（非截断）

| 源 | 20 s 内下载 | 速度 | TTFB | 4.53TB 整库 |
|---|---:|---:|---:|---:|
| mirror_danbooru | 56 MB | **2.79 MB/s = 22.3 Mbps** | 2427 ms | 451.7 h ≈ 18.8 d |
| mirror_gelbooru | 38 MB | **1.89 MB/s = 15.1 Mbps** | 2494 ms | 665.6 h ≈ 27.7 d |
| mirror_gelbooru2 | 58 MB | **2.89 MB/s = 23.1 Mbps** | 2071 ms | 436.1 h ≈ 18.2 d |
| modelscope | 65 MB | **3.25 MB/s = 26.0 Mbps** | 528 ms | 387.2 h ≈ 16.1 d |

- 这次 20 s 内只收了 38–65 MB，没碰到 200 MB 上限 → **是真实持续速度，不是截断值**。
- 三源平均（除 TTFB 外）：**2.52 MB/s = 20.2 Mbps → 8.6 img/s**；整库 ~499 h ≈ 20.8 d。
- ModelScope 单流 3.25 MB/s 比 hf-mirror 略快，**TTFB 528 ms 也明显好于 2.4 s**（国内源，但那是 danbooru2024_nl 分片，非 gelbooru2026）。
- **这台 A100 平台只有 ~2.5–3.25 MB/s**：A100 256px 需要 11.1 MB/s → **仅 0.23×**；
  512px 需要 2.78 MB/s → 0.91×（刚好卡边）；1024px 需要 0.69 MB/s → 3.6× 富余。
  → 256px 阶段被下载限制到 ~8.6 img/s（1 epoch ~20.8 天）；512px 也是 8.6 img/s；**1024px 反而算力瓶颈、带宽没问题**。
  → 与之前那台"46 MB/s"的机器（其实那是 AMD 平台）对照：**同样叫 A100 平台，不同实例带宽能差 10–20 倍**；
  在选机器前用 20 s 长测（不是 20 MB 短测）确认。
- A100 平台改从 512px 起（带宽刚好够、算力 9.5 img/s）比 256px（缺 3 倍带宽）更合理；或把带宽提上去。

## 2026-12-26 08:3x AMD 平台（host `j-p4gbl...`）并发 4 连接实测（新证据）

```
python 1.py --only mirror_danbooru --concurrency 4 --duration 20      # 上限默认 500 MB/连接
[mirror_danbooru]  2.00 GB in 8.9s -> 225.7 MB/s (=1806 Mbps), TTFB≈1843ms, status=206
  每连接: 500MB/8.0s=62.9MB/s, 500MB/8.1s=61.6MB/s, 500MB/7.4s=67.8MB/s, 500MB/8.9s=56.4MB/s
  若整库 4.53TB 都以此速率: 5.6 小时
```

- **4 条并发合计 225.7 MB/s ≈ 1.8 Gbps**（每连接 56–68 MB/s，且都被 500 MB/连接 上限提前截断 → 实际稳态可能更高）。
- 单连接 46–47 MB/s（200 MB 截断）→ 4 并发 225.7 MB/s ≈ **4.8×**：**是单连接限速，不是机房总带宽**。
  要充分利用，训练数据管线用**多线程/多连接并行 Range 下载**（`requests` Session / aiohttp / 多 worker），别指望单流。
- 换算：数据供给 **774 img/s**；整库 4.53TB **5.6 h**。
  A100 256px 只需 11.1 MB/s → 20× 余量；512px 81×；1024px 325×。**AMD 平台数据绝不是瓶颈**（它只有算力瓶颈）。
- 注意：这次下载 2.0 GB 到内存丢弃（`-o /dev/null`），**50 GB 盘没被占**；脚本本身不落盘。

### 实测汇总表（截至 2026-12-26 08:3x）

| 主机 / 平台 | 测法 | 速度 | 供给 img/s | 4.53TB 整库 | 256px 带宽够吗(A100 需 11.1MB/s) |
|---|---|---:|---:|---:|---|
| A100 平台 #1 `qe3bcd...` | 20MB 短测 1 连接 | 5.04 MB/s | 17.3 | 250 h | 0.45× 不够 |
| AMD `j-g5kyl7...` | 20MB 短测 2 次 | 17.54 MB/s | 60.1 | 71.7 h | 1.58× 够（对 A100 算力需求） |
| AMD `j-p4gbl...` | 200MB×3 源 | 46.6 MB/s | 159.6 | 27.0 h | 4.2× |
| AMD `j-p4gbl...` | **4 并发** | **225.7 MB/s** | **774** | **5.6 h** | **20×** |
| A100 平台 #2 `na9851...` | 20 s 持续、3 源 hf-mirror | 2.52 MB/s | 8.6 | 499 h | 0.23× **不够** |
| A100 平台 #2 | 20 s 持续 modelscope | 3.25 MB/s | 11.1 | 387 h | 0.29× 不够 |

结论：
1. **带宽是"某台实例"的属性，不是"平台"的属性**（A100 平台 2 台差 1.8–20 倍）。每次换机器/换实例都要重测。
2. **A100 平台 #2（当前）带宽仅 ~2.5–3.25 MB/s**：256px 阶段不现实（8.6 img/s，1 epoch 20.8 天）；
   512px 刚好卡边（0.91×）；1024px 没问题。要么提带宽/开多连接（先测 --concurrency 4），要么从 512px 起步。
   建议先在这台上也跑一次 `--concurrency 4` 看是不是同样单连接限速（若 4 并发≈4 倍，即可解）。
3. **AMD 平台并发后 1.8 Gbps → 带宽不是问题**；训练时的数据读取必须用多连接（≥4 流），单线程会浪费 4.8 倍。

---

## 2026-12-26 08:4x A100 平台又一台（host `le3c3027...task0-0`，/tmp/code）4 并发 20 s：**并发无效，反而更慢**

```
python 1.py --only mirror_danbooru --concurrency 4 --duration 20
[mirror_danbooru]  0.03 GB in 20.5s -> 1.7 MB/s (=14 Mbps), TTFB≈3613ms, status=206, final host=cas-bridge.xethub.hf.co
  每个连接: 14MB/20.0s=0.7MB/s, 5MB/20.3s=0.2MB/s, 3MB/20.2s=0.1MB/s, 13MB/20.5s=0.6MB/s
  若整库 4.53TB 都以此速率: 744.6 小时
```

- 4 并发合计只有 **35 MB / 20.5 s = 1.7 MB/s ≈ 14 Mbps**，比 A100 #2 单连接（2.52 MB/s）还低——**并发没有用**。
  4 条连接互相不均（14/5/3/13 MB，0.7/0.2/0.1/0.6 MB/s），没有线性放大 → **瓶颈是实例出口，不是单连接限速**。
- 换算：数据供给 **5.83 img/s**；整库 4.53TB 要 **~744 h ≈ 31 天**。
  A100 算力需要：256px 11.1 MB/s → **0.15×**；512px 2.78 → **0.61×**（不够）；1024px 0.69 → 2.46×（够）。
- 与 AMD 平台 4 并发 225.7 MB/s（4.8 倍放大）**完全相反**：A100 平台这些实例的出口带宽极差且多连接无用。

### 更新后的汇总（加到上表末尾）

| 主机/平台 | 测法 | 速度 | 供给 img/s | 整库 4.53TB | A100 256px 够吗 |
|---|---|---:|---:|---:|---|
| A100 #1 qe3bcd | 20MB 单连 | 5.04 MB/s | 17.3 | 250 h | 0.45× 不够 |
| AMD j-g5kyl7 | 20MB ×2 | 17.54 MB/s | 60.1 | 71.7 h | 1.58× |
| AMD j-p4gbl | 200MB×3源 | 46.6 MB/s | 159.6 | 27 h | 4.2× |
| AMD j-p4gbl | 4 并发 | 225.7 MB/s | 774 | 5.6 h | 20× |
| A100 #2 na9851 | 20 s 单连（3 源均）+modelscope | 2.52（3.25）MB/s | 8.6（11.1） | 499（387）h | 0.23× 不够 |
| **A100 #4 le3c30** | **4 并发** | **1.7 MB/s** | **5.83** | **744 h** | **0.15× 严重不够** |

结论（更新）：**不是"开并发就能解"**——AMD 平台是单连接限速（并发 4.8×），A100 平台这些实例是总出口极小（并发无效甚至更差）。
A100 当前实例只有 ~1.7–3.25 MB/s，256px/512px 都不可行，**1024px 带宽够（0.69 MB/s 需求）但单卡算力 2.4 img/s × 31 天/epoch 是数月级**。
现实做法：要么换/买带高出口带宽的 A100 实例（先测 20 s 单连 + 4 并发），要么改用带宽好的 AMD 那台（但它算力只有 ~1/3）。
**不要再按"平台"选机器，只能用实测数据选实例。**
