# 两种 workspace 配置下的持久化方案（二选一，不是组合）

> 2026-12-26 用户明确：**只有两种配置，二选一**——
> - **配置 A：25GB workspace，关机后保留**（当前全空）
> - **配置 B：100GB workspace，关机后全部清除**（无其它持久盘）
>
> 不会同时拥有两者。硬件固定：AMD Radeon PRO W7900D 48GB（ROCm）、55GB RAM、带宽约 1.8Gbps（4 并发实测）。
> 两个配置的共同点：**训练的唯一"真相源"是远端存储里的 checkpoint + manifest**；本地都是缓存。
> 区别只在"本地能缓存多少、开机后要重建多少"。

## 0. 先决策：用哪种配置

| | 配置 A：25GB 保留盘 | 配置 B：100GB 临时盘 |
|---|---|---|
| 关机后 | 文件还在 | 全部清空 |
| 开机后要做什么 | 直接继续（代码/基础模型都在；镜像自带 torch2.12+ROCm） | **必须**从远端/仓库重建：装小包、下权重、拉 checkpoint、跑 bootstrap.sh |
| 本地能放什么 | 只装小包（~2GB）+ Spark/VAE 3.7 + **1 份** resume 9.65 = **~15.6GB**，余 ~9.4 | 全部可放：小包、GGUF、多份 checkpoint、数据缓冲…但关机即失 |
| checkpoint 安全来源 | 远端（**必须**上传，不能只靠本地盘） | 远端（**必须**上传，本地是临时的） |
| 推荐用途 | **长期训练（推荐）**：省去每次开机重建 | 一次性/短试验，或关机前必须确认已上传 |

**建议选配置 A（25GB 保留）**做主训练：权重不用每次重下、小包不用重装，只把 checkpoint 传到远端。
配置 B 也能训，但每次开机都要 `bootstrap.sh` 重建（**不用装 ROCm/torch**——官方镜像自带 torch 2.12.0+rocm7.14.1 + ROCm，
不占 workspace；只需装小包 + 拉 ~9.7GB checkpoint，几十秒到几分钟）。

## 1. 公共部分：远端的 checkpoint 真相源（两种配置都一样）

### 1.1 保存内容与大小（一份 resume）

```
ckpt-{step}/
  model.safetensors          bf16 可训练参数（含 adapter）      ~3.21 GB
  optimizer_muon.safetensors Muon momentum bf16                 ~3.21 GB
  optimizer_adamw.safetensors 小 AdamW 组 m,v（<1MB）
  ema.safetensors            EMA bf16                            ~3.21 GB
  trainer_state.json         step/epoch/lr/rng/data cursor/config hash
  meta.json                  每文件 sha256 + 格式版本 + step + created_at
                             一份合计 ≈ 9.7 GB
```

`best/`：只放 `model.safetensors`（+meta）≈ 3.21 GB，里程碑时上传远端。

### 1.2 保存流程（每 500 步 或 20 分钟，以先到为准）

1. 写到本地临时目录 `out/.incoming-{step}/`（用 `$WORKSPACE_TMP`，见各配置节），
   写出每个文件并 `flush`+`fsync`。
2. 全部写完 → `os.replace` 改名为 `out/ckpt-{step}/`（原子）。
3. **立即异步上传**远端（`rclone copy --transfers 4 --checksum`，或 OSS/COS CLI，或 ModelScope SDK）
   → **读回远端对象 sha256 与 `meta.json` 比对** → 更新远端 `latest.json`（指向这个 step）
   → **只有校验通过才算保存成功**。
4. 校验通过后，才允许删本地更旧的 checkpoint。
5. 训练线程不被上传阻塞（后台线程/队列）；进程退出前 `sync_now --wait` 同步等待完成。

### 1.3 恢复流程（`bootstrap.sh` / `--resume auto`）

1. 从远端读 `latest.json` → 得到 step；
2. `rclone copy hzr:YunHui/ckpts/ckpt-{step} → 本地`（或 OSS/COS 对应命令）；
3. 逐文件 sha256 校验；**坏一个就回退到上一步**（远端保留最近 2–3 份 resume 的 manifest）；
4. `trainer_state.json` 恢复 step/lr/rng/data cursor（数据是流式：cursor 只需 source/shard/sample 索引）；
5. 继续训练。

### 1.4 丢失窗口

= "最后一次成功上传之后"的步数。上传速度待测（下载实测 4 并发 225.7MB/s → 9.7GB 约 43s；
上传若只有 20MB/s → 9.7GB 约 8 分钟）。每 20 分钟保存 → 最多丢 20 分钟（上传若很慢就把间隔拉长）。

**优先级**（想减少上传量时按此砍）：
1. `model` 必须传；
2. `optimizer_muon` 不传 = 断点恢复时 Muon momentum 清零、训练会抖一下但能继续（降级方案，省 3.21GB）；
3. `ema` 可每 2 个保存点传一次（丢一点 EMA 无妨）。

### 1.5 持久化目的地（待确认）

`local_dir | s3(OSS/COS/S3/minio) | modelscope` 做成可插拔 backend。请你给一个能用的：
- 阿里云 OSS / 腾讯 COS / S3 桶（`rclone` 配置 `hzr:`），**推荐**（吞吐、校验、断点续传都现成）
- ModelScope 私有数据集仓库（国内可达；大小/限速待测）
- 平台自带持久盘/快照（若有就不需要远端上传了——但你说**没有**，所以必须走对象存储）

**另需确认**：该存储的**上传速度**（测一次 3GB 上传）→ 决定 checkpoint 间隔；给一个 bucket 或一个 ModelScope 私有仓的访问方式即可。

---

## 2. 配置 A：25GB 保留 workspace（推荐做主训练）

### 2.1 预算

| 项 | GB |
|---|---:|
| 代码/配置/日志/样例图 | 0.3 |
| **ROCm / torch 2.12.0+rocm7.14.1**（官方镜像自带，**不占 workspace 配额**——用户 2026-12-26 确认） | 0 |
| 只加装的小包：transformers 4.57.1、diffusers、safetensors、datasets 等（arm 基座外） | ~2.0 |
| Spark safetensors（bf16） | 3.43 |
| Qwen-Image VAE | 0.25 |
| **1 份** rolling resume（model+Muon+EMA+小文件） | 9.65 |
| **合计** | **~15.6 / 25**，余 **~9.4** |

> 环境口径更新（用户 2026-12-26）：**官方镜像已带 ROCm + torch 2.12.0+rocm7.14.1，且不计入 workspace 空间**。
> 所以"装环境 8GB"从预算里划掉了；需要装的只有 Python 包（transformers==4.57.1 等，~2GB）。
> 已确认 **torch 2.12.0+rocm7.14.1 自带 `torch.optim.Muon`**：从 PyTorch v2.10.0/v2.12.0 源码核对（`torch/optim/_muon.py`，
> 13,619 B）—— 构造签名为 `(params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True,
> ns_coefficients=(3.4445,-4.775,2.0315), eps=1e-7, ns_steps=5, adjust_lr_fn=None)`；
> **只接受 2D 参数**（1D 抛 ValueError）；`adjust_lr_fn` 只支持 `original` / `match_rms_adamw`（**没有** 2.16 的
> `spectral_unclamped`——但我们默认用 `match_rms_adamw`，没问题）；`momentum_buffer = torch.zeros_like(p.grad)`
> （grad bf16 → buffer bf16）；NS 里 `ortho_grad = grad.bfloat16()`，**在 ROCm 上要实测 bf16 矩阵乘是否正常**。
> 版本上无阻碍：有 Muon、API 与我们计划一致。

- 25GB **放得下 1 份 resume 但放不下 2 份**（写第 2 份需要额外 9.65GB）。
- 25GB **放不下** GGUF 对拍（3.42GB）、多份 checkpoint、数据缓存。
- **两个做法（推荐第一个）**：
  - **(A1) 只存 1 份 resume 在本地，写新的前先确认旧的已上传远端**：
    上传旧的并校验通过 → 删本地旧的 → 写新的到同一路径。中间如果崩了，从远端恢复旧的，不丢。
  - **(A2) 25GB 只放代码+环境+基础模型（约 12GB，余 13GB）**，checkpoint 完全不留本地，永远从远端拉；
    写 checkpoint 的临时目录放在这 13GB 里（写一份 9.7GB，写完上传再删）。更简单、安全。
- GGUF 对拍文件用完即删（临时下载到 25GB 盘的剩余 3.37GB 里，测完删；下载 3.42GB 可能差一点点 →
  可以把 Qwen VAE / 别的临时挪，或只下 Q8_0 1.82GB 测）。

### 2.2 25GB 模式的保存/恢复差异

- 写入临时目录用 `$WORKSPACE_TMP/out/.incoming-{step}/`（就在 25GB 盘内，有 13GB 空闲足够一份）。
- 因为不能同时放两份 resume：**上传校验通过后才删旧的**；写新 resume 前，必须保证当前本地 resume 已上传过
  或直接删掉（远端已有）。
- `TMPDIR/HF_HOME/TORCH_HOME/PIP_CACHE_DIR`：**不能**放持久盘（会把它填满）。建议：
  - `PIP_CACHE_DIR` 设 `/tmp/pip-cache`（系统 /tmp 或内存盘，重启清掉无所谓；**前提是系统盘/`/tmp` 不是 25GB 这个盘**——请确认）。
  - 若 `/tmp` 就在 25GB 上 → 必须设 `--no-cache-dir` 装包；`TMPDIR` 指向一个小目录并定期清。
  - **请确认 `/tmp`、`/root/.cache` 是否算在 25GB 配额里**。若算，所有这些都改成 `/tmp` 下的临时目录或环境变量重定向到小目录，并清空。

### 2.3 25GB 模式下的开机/关机

- 关机前：`sync_now --wait`（已由 SIGTERM handler 自动挂）；本地 resume 保留即可。
- 开机后：直接 `python -m yunhui_anime.train --resume out/ckpt-{last}`；环境/权重都在，不用重装。
- 若某次没来得及上传 → 从远端恢复上一次成功的；写代码时保证 `latest.json` 只在校验后更新。

---

## 3. 配置 B：100GB 临时 workspace（关机全清）——无状态模式

### 3.1 预算（每次开机重建，全可重建；关机清零）

| 项 | GB |
|---|---:|
| **官方镜像自带** ROCm + torch 2.12.0+rocm7.14.1（不占 workspace；用户 2026-12-26 确认） | 0 |
| 只加装 Python 包（transformers 4.57.1、diffusers 等）+ pip 缓存 | 2–4 |
| Spark safetensors + VAE | 3.7 |
| GGUF 16-bit 对拍（可删） | 3.42 |
| checkpoint 写临时目录（1 份 resume 9.7 + 暂存） | ~20 |
| 数据流式缓冲（一个 tar 3.7GB + 8 个并发 Range 块 + 解码队列） | 4–8 |
| VAE debug latents（≤1000 张） | ≤1 |
| 日志 / 样例图 | 2 |
| **合计** | **~50–55 / 100**，余 45+ |

全部东西在关机时丢失，**全部可从远端/仓库重建**。

### 3.2 配置 B 的启动流程（每次开机都要做）

```
bootstrap.sh（放在远端/仓库/git，开机先拉它）:
 1) 环境：**不用装 ROCm/torch**（官方镜像自带 torch 2.12.0+rocm7.14.1 + ROCm，不占总空间）；
    只需 pip install transformers==4.57.1 + diffusers + safetensors + datasets 等（国内镜像）。
    （用与配置 A 完全相同的 pip freeze 文件；如有 wheel 缓存也在远端）
 2) 设 HF_ENDPOINT=https://hf-mirror.com 下载 Spark safetensors + Qwen VAE（固定 revision + sha）
 3) 读远端 latest.json → 拉 ckpt-{step}（~9.7GB，实测下载 225MB/s 时约 43s）
 4) 逐个 sha256 校验；坏一个回退到上一个 step
 5) python -m yunhui_anime.train --config ... --resume out/ckpt-{step}
```

- **每次开机后的重建时间**：装小包（transformers 等，~1–2 分钟）+ 拉模型几十秒 + 拉 checkpoint 几十秒（视上传/下载带宽）。
  平台若给的是"关机即清空"，这一步无法避免——所以**配置 A（25GB 保留）更适合长期训练**。
- 训练过程中的 checkpoint 仍然是：本地临时目录写 → 上传远端 → 校验 → 更新 latest.json → 才能删本地。
- `TMPDIR/HF_HOME/TORCH_HOME/PIP_CACHE_DIR` 都可以指在 100GB 盘（`$WORKSPACE`），关机清零。
- 关机前 `sync_now --wait`；没上传的步会丢（配置 B 丢的是"临时盘+未上传的步"）。

### 3.3 100GB 模式的注意点

- **不要把"唯一一份"任何东西只放 100GB**：代码/环境清单/基础模型都放仓库或远端。
- 100GB 够做多份 checkpoint 的临时保留，但**离开关机前必须已上传**（校验通过、latest.json 更新）。
- `bootstrap.sh`、`pip freeze` / 锁文件，都应提交在仓库里（本仓库会带），不依赖临时盘。

---

## 4. 两种配置共同要改的代码接口

```
src/yunhui_anime/train/checkpoint.py
  save_checkpoint(step) -> 写本地临时 → replace → 返回上传句柄
  verify_remote(step)   -> 读回 sha256 比对
  sync_now(wait=True)   -> 同步上传所有待上传内容（SIGTERM handler 调用）
  resolve_resume("auto")-> 本地有则用本地；否则读远端 latest.json 下载并校验
src/yunhui_anime/train/storage.py
  class Store:  local_dir | s3 | modelscope   (put/get/list/sha256/latest)
scripts/bootstrap.sh        # 建环境 + 下权重 + 拉 checkpoint（配置 B 必须，A 也可用）
scripts/sync_ckpt.sh        # rclone copy / ossutil cp 的单命令包装
```

环境变量约定：
- `HZR_WORKSPACE`：当前 workspace 根（配置 A=25GB 路径，配置 B=100GB 路径）
- `HZR_STORE`：远端 backend 串（`s3:...` / `modelscope:...` / `local:/mnt/persist/...`）
- `HZR_CKPT_INTERVAL_STEPS=500`，`HZR_CKPT_INTERVAL_MIN=20`
- `HF_ENDPOINT=https://hf-mirror.com`（云机必须）
- `PIP_CACHE_DIR/ TMPDIR / HF_HOME / TORCH_HOME` 按配置 A/B 分别设置（A 要挪开，B 指到 workspace）

## 5. 仍需你确认

1. **用配置 A 还是配置 B 做主训练**？（推荐 A：25GB 保留；B 每次开机要重装小包+下权重+拉 checkpoint）
2. **远端持久化目的地**：OSS / COS / S3 / ModelScope 私有仓 / 其它——给一个能用的 + 它的上传速度。
3. **`/tmp`、`/root/.cache`、系统盘是否计入 25GB 配额**？（配置 A 要据此设定缓存目录）
4. 是否接受"Muon momentum 不随 checkpoint 上传"的降级续训（省 3.21GB/次；续训时 momentum 归零）。
5. 平台有没有"关机前自动执行脚本"的钩子？（没有就靠我们的 SIGTERM handler + 手动 `sync_now`）
