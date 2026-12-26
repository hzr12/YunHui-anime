"""YunHui-anime 显存 / 内存 / 磁盘预算估算器（纯算术，不加载模型；CPU 可跑）.

用法:
    python tools/memory_budget.py
    python tools/memory_budget.py --layers 30 --d 1536 --mlp 6144 --vram-gb 40

数字按架构公式估算，用来在写训练代码前定 micro-batch / checkpoint 策略；
真实峰值以 scripts/probe_env.py 在目标卡上实测的一步为准。
"""
from __future__ import annotations

import argparse
import math


def block_shapes(d: int, mlp: int) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    """每个 DiT block 的 2D 权重 (out, in)：主干矩阵（Muon 组）与 adaln（小矩阵）."""
    core = [
        ("attn.qkv", 3 * d, d),
        ("attn.out", d, d),
        ("cross.q", d, d),
        ("cross.k", d, d),
        ("cross.v", d, d),
        ("cross.out", d, d),
        ("mlp.gate", mlp, d),
        ("mlp.up", mlp, d),
        ("mlp.down", d, mlp),
    ]
    adaln = [
        ("adaln.in", 256, d),
        ("adaln.out", 6 * d, 256),
    ]
    return core, adaln


def adapter_shapes(ad: int, adapter_mlp: int, out_dim: int) -> list[tuple[str, int, int]]:
    s: list[tuple[str, int, int]] = []
    for i in range(2):
        s += [
            (f"adapter{i}.qkv", 3 * ad, ad),
            (f"adapter{i}.out", ad, ad),
            (f"adapter{i}.gate", adapter_mlp, ad),
            (f"adapter{i}.up", adapter_mlp, ad),
            (f"adapter{i}.down", ad, adapter_mlp),
        ]
    s.append(("adapter.proj", out_dim, ad))
    return s


def time_embed_shapes(d: int) -> list[tuple[str, int, int]]:
    return [("time.fc1", 4 * d, d), ("time.fc2", d, 4 * d)]


def ns_flops(m: int, n: int, ns_steps: int) -> float:
    """torch.optim.Muon._zeropower_via_newtonschulz 的矩阵乘 FLOPs（每次 matmul 2mnk）."""
    k = min(m, n)
    a = max(m, n)
    # 每次迭代：X @ X^T  (2 a k^2) + Gram @ Gram (2 k^3) + Gram @ X (2 a k^2)
    return (4 * a * k * k + 2 * k * k * k) * ns_steps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=1536)
    p.add_argument("--layers", type=int, default=30)
    p.add_argument("--mlp", type=int, default=6144)
    p.add_argument("--adapter-d", type=int, default=2048)
    p.add_argument("--adapter-mlp", type=int, default=4096)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--te-gb", type=float, default=3.42, help="Spark bf16 权重常驻显存")
    p.add_argument("--vae-gb", type=float, default=0.25)
    p.add_argument("--vram-gb", type=float, default=40.0)
    args = p.parse_args()
    d, mlp, L = args.d, args.mlp, args.layers
    GB = 1e9

    core, adaln = block_shapes(d, mlp)
    adapter = adapter_shapes(args.adapter_d, args.adapter_mlp, d)
    time2d = time_embed_shapes(d)

    # ---- parameters ----
    core_p = sum(o * i for _, o, i in core) * L
    adaln_p = sum(o * i for _, o, i in adaln) * L
    adapter_p = sum(o * i for _, o, i in adapter)
    time_p = sum(o * i for _, o, i in time2d)
    # 1D/embedding-ish: norms, patchify/final(2D 但小), etc.
    small_tail = 4 * d * L + 2 * d + 2 * d * 64  # norms + final norm + patch/final
    total = core_p + adaln_p + adapter_p + time_p + small_tail

    # Scenario A: Muon on every 2D matrix (core + adaln + adapter + time_mlp).
    muon_a = core_p + adaln_p + adapter_p + time_p
    adamw_a = total - muon_a
    # Scenario B: Muon only on internal attn/mlp (core); everything else AdamW.
    muon_b = core_p
    adamw_b = total - muon_b

    print("== 参数（只算可训练部分；不含冻结的 Spark / VAE）==")
    print(f"DiT: {L} 层, d={d}, mlp={mlp}; adapter d={args.adapter_d}, mlp={args.adapter_mlp}")
    print(f"  core 2D (attn/cross/mlp)      : {core_p/1e9:.4f} B")
    print(f"  adaln 2D                      : {adaln_p/1e9:.4f} B")
    print(f"  adapter 2D                    : {adapter_p/1e9:.4f} B")
    print(f"  time-embed MLP 2D             : {time_p/1e9:.4f} B")
    print(f"  1D norms + patch/final head   : {small_tail/1e9:.4f} B")
    print(f"  TOTAL trainable               : {total/1e9:.4f} B   (目标 1.5–2.0B)")
    print()

    def muon_mem(muon_p: float, adamw_p: float, param_bytes: int, grad_bytes: int,
                 muon_bytes: int, adamw_state_bytes: int) -> float:
        return (muon_p * (param_bytes + grad_bytes + muon_bytes)
                + adamw_p * (param_bytes + grad_bytes + adamw_state_bytes)) / GB

    print("== 显存账 1: 参数 + 梯度 + 优化器（不含激活；单位 GB = 1e9 B）==")
    rows = [
        ("Muon(A: 全部 2D) bf16 参数/梯度/momentum; AdamW 1D fp32 m,v",
         muon_mem(muon_a, adamw_a, 2, 2, 2, 8)),
        ("Muon(B: 仅 core) bf16 参数/梯度/momentum; 其余 AdamW fp32 m,v",
         muon_mem(muon_b, adamw_b, 2, 2, 2, 8)),
        ("AdamW 全量 bf16 参数/梯度 + fp32 m,v (无 master)",
         total * (2 + 2 + 8) / GB),
        ("AdamW 全量 bf16 参数/梯度 + bf16 m,v",
         total * (2 + 2 + 4) / GB),
        ("AdamW 全量 bf16 参数 + bf16 梯度 + fp32 master + fp32 m,v",
         total * (2 + 2 + 4 + 8) / GB),
        ("Muon 全量 2D, fp32 参数/梯度/momentum (最稳、最占显存)",
         (muon_a * (4 + 4 + 4) + adamw_a * (4 + 4 + 8)) / GB),
    ]
    for name, v in rows:
        print(f"  {v:6.2f} GB  {name}")
    best = rows[0][1]
    print(f"\n  → 默认取 A: {best:.2f} GB，比 bf16参数+fp32状态 的 AdamW 省 {rows[2][1]-best:.2f} GB，"
          f"比 fp32 Muon 省 {rows[5][1]-best:.2f} GB。")
    print("  * 省下来的是优化器状态：Muon 对每个 2D 矩阵只留 1 份 bf16 momentum（无 v），")
    print("    且允许参数/梯度保持 bf16。'bf16 无 master' 本身不是 Muon 的专属优势——bf16 参数的 AdamW 同样省参数显存，")
    print("    但它的 m/v 仍是 fp32（8B/param）；若把 AdamW 的 m/v 也降到 bf16，则只比 Muon 多约 "
          f"{rows[3][1]-best:.2f} GB（精度风险更大）。")
    print("  * 数值稳定优先时可切到 fp32 Muon（最后一行，约 "
          f"{rows[5][1]:.1f} GB），40GB 卡在 1024px 单样本下仍可能放得下，需 probe 实测。")
    print("  * 上表未计 EMA。建议 EMA 放 GPU bf16 shadow (+%.2f GB) 或 CPU fp32（每 N 步更新）。"
          % (total * 2 / GB))
    print()

    # ---- NS compute ----
    all_muon_shapes = list(core) * L + list(adaln) * L + adapter + time2d
    ns = sum(ns_flops(o, i, args.ns_steps) for _, o, i in all_muon_shapes)
    print("== Muon 的 Newton-Schulz 额外计算 / 每 optimizer step ==")
    print(f"  ns_steps={args.ns_steps}: ~{ns/1e12:.1f} TFLOPs/step（只随参数形状变，与 micro-batch 无关）")
    for bpx, tok in [(256, 256), (512, 1024), (1024, 4096)]:
        per_sample = 6 * total * tok
        for beff in (32, 64, 128):
            f = per_sample * beff
            print(f"  {bpx}px 有效batch={beff:3d}: fwd+bwd {f/1e12:7.1f} TFLOPs, NS 占 {ns/f*100:5.1f}%")
    print("  → 必须把梯度累积到有效 batch≥64（256px 更需 ≥128）再调用 optimizer.step()，否则 NS 的相对开销很大。")
    print()

    # ---- activation / VRAM ----
    fixed = best + args.te_gb + args.vae_gb + 1.0  # CUDA context + allocator 1 GB
    print("== 显存账 2: 加激活（gradient checkpointing 开、flash/mem-efficient SDPA、bf16）==")
    print(f"  固定项 = Muon 参数/梯度/优化器 {best:.2f} + Spark {args.te_gb:.2f} + VAE {args.vae_gb:.2f} + context 1.00 = {fixed:.2f} GB")
    for bpx, tok in [(256, 256), (512, 1024), (1024, 4096)]:
        for b in (1, 2, 4):
            tokens = b * tok
            if tokens > 8192:
                continue
            stored = L * tokens * d * 2                 # 各 block 的输入（checkpoint 保存）
            working = 2.5 * tokens * d * 2 * 2          # 单个 block 重算的瞬态，粗估
            est = fixed + (stored + working) / GB + 1.5  # 1.5 GB 碎片/余量
            print(f"  {bpx:4d}px B={b} tokens={tokens:5d}: ~{est:5.1f} GB  (stored {stored/GB:.2f} + working {working/GB:.2f})")
    print("  → 1024px 单样本（4096 tokens）应在 20GB 级别，40GB 可放；实际以 probe 实测为准。")
    print("  * 未计：VAE encode 瞬时激活（在 DiT 前，可对 1024px 用 tiling/slicing 并 del 后释放，+2~4GB 峰值）；")
    print("    未计 EMA if GPU；未计 CUDA Graph / compile。")
    print()

    print("== 55GB 主机内存预算（AMD 云机，示例）==")
    for n, v in [("python + torch/transformers 常驻 (每进程)", 3.0), ("DataLoader workers 2 × ~1.5GB", 3.0),
                 ("pinned/prefetch 缓冲", 1.5), ("checkpoint 组装暂存 (bf16)", 3.5),
                 ("EMA CPU fp32 shadow", 6.4), ("随机/监控/日志/其他", 2.0), ("余量（页面缓存等）", 35.6)]:
        print(f"  {n:<44s} {v:5.1f} GB")
    print("  → num_workers≤2、prefetch_factor=2；全流式，不 load 全量 metadata/图片；")
    print("    可选：把 Muon momentum / AdamW大状态 offload 到 CPU RAM（但每步 PCIe 往返、会明显拖慢，非默认）。")
    print()

    print("== 两种 workspace 配置，二选一（不会同时拥有；checkpoint 真相源 = 远端，见 docs/PERSISTENCE.md）==")
    print("\n[配置 A] 25GB workspace（关机保留，推荐做主训练）:")
    lines_a = [
        ("代码/配置/日志/样例图", 0.3), ("只加装小包 (transformers 4.57.1/diffusers 等) + pip 缓存", 2.0),
        ("ROCm/torch 2.10.0（官方镜像自带，不占 workspace）", 0.0),
        ("Spark safetensors (bf16)", 3.43),
        ("Qwen VAE", 0.25),
        ("rolling resume checkpoint (model 3.21 + Muon momentum 3.21 + EMA 3.21 + 小文件)", 9.65),
    ]
    for n, v in lines_a:
        print(f"  {n:<70s} {v:5.2f} GB")
    print(f"  合计 {sum(v for _, v in lines_a):.2f} GB / 25GB，余 {25 - sum(v for _, v in lines_a):.2f} GB。")
    print("  * 放不下 GGUF 对拍 (3.42GB) 与原子写第二份 resume → 写新的前先上传校验旧的、再删旧的；永久副本在远端。")
    print("  * 取消所有全量 latents/图片缓存与 dataset 预下载；数据按 hf-mirror 多连接 HTTP Range 流式读。")
    print("  * 20M 图（源数据 ~4.53TB）不可能放进 25GB：约 8.6 万张就满盘。")
    print("  * /tmp、/root/.cache 若计入 25GB → 用 --no-cache-dir 或重定向 TMPDIR/HF_HOME/PIP_CACHE_DIR。")
    print("\n[配置 B] 100GB workspace（关机全部清除，全部可重建，每次开机 bootstrap.sh 重建）:")
    lines_b = [
        ("ROCm/torch 2.10.0 官方镜像自带(0) + 只加装小包/pip 缓存", 3.0),
        ("Spark safetensors + Qwen VAE", 3.68),
        ("GGUF 16-bit 对拍（可删）", 3.42),
        ("checkpoint 写临时目录（1 份 resume + 暂存）", 20.0),
        ("数据流式缓冲（tar 3.7GB + 8 个并发 Range 块 + 解码队列）", 6.0),
        ("VAE debug latents（≤1000 张）+ 日志/样例图", 3.0),
    ]
    for n, v in lines_b:
        print(f"  {n:<70s} {v:5.2f} GB")
    print(f"  合计 {sum(v for _, v in lines_b):.2f} GB / 100GB，余 {100 - sum(v for _, v in lines_b):.2f} GB。")
    print("  * 关机全丢 → 唯一一份绝不能只放这里；每次开机 bootstrap.sh 重装环境、下权重、从远端拉 checkpoint。")
    print("  * 不要把 dataset metadata parquet (4.1+0.7GB) 整份读进内存；只流式读需要的列。")
    print()

    print("== 1024×1024 上限：tokens 与潜变量大小 ==")
    for bpx in (256, 512, 768, 1024):
        lat = (bpx // 8) ** 2 * 16 * 2
        tok = (bpx // 16) ** 2
        print(f"  {bpx}px: latent {bpx//8}×{bpx//8}×16, {lat/1024:.0f} KB/图, DiT tokens={tok}")
    print("  1024×1024 为上限（两边≤1024 且面积≤1024²）；桶边长取 16 的倍数（VAE 8× × patch 2）。")
    print("  25GB/100GB 盘上全量潜变量缓存都不可行：1024px 512KB/张 → 20M 张 = 10.5 TB；只在线编码。")


if __name__ == "__main__":
    main()
