# ComfyUI 集成（YunHui-anime）

## 交付形态

自定义节点包 `comfy/ComfyUI-YunHui-anime/`（复制到 `ComfyUI/custom_nodes/`）。
不改 ComfyUI 上游源码；上游本身不认识本架构，"支持 ComfyUI 加载" = 安装本节点包后
T2I/I2I 工作流可运行。

## 文件放置

| 文件 | 位置 |
|---|---|
| `YunHui-anime-v0.1.safetensors`（DiT+adapter 单文件 BF16） | `ComfyUI/models/diffusion_models/` |
| `YunHui-anime-v0.1.json`（配置元数据） | 同上（与 safetensors 同目录） |
| Spark-X2.6-1.7B（safetensors 目录或 GGUF） | `ComfyUI/models/text_encoders/` |
| `qwen_image_vae.safetensors` | `ComfyUI/models/vae/`（用原生 VAELoader） |

## 节点

1. **YunHuiAnimeLoader** → `MODEL` / `adapter`：读单文件 + 配置 JSON，构建 YunHuiDiT + SparkTextAdapter。
2. **YunHuiAnimeSparkEncode** → `conditioning`：text + backend(safetensors|gguf) + max_tokens≤128；
   空文本 = CFG 无条件分支（context=0, mask 全 False → cross-attn 输出恒 0，与训练一致）。
3. **YunHuiAnimeFlowSampler** → `latent`：flow Euler（steps/cfg/shift/seed/strength）；
   `strength=1.0` = T2I；`strength<1.0` + 可选 `latent` 输入 = SDEdit I2I。

分辨率上限 1024×1024（latent 128×128，patch 2 后 4096 token）。

## 采样约定（与训练严格一致）

- t 的网格：`t' = shift·u/(1+(shift-1)·u)`，u 均匀 [0,1]，shift=3；
- x_t = (1−t)·z0 + t·ε，预测 v=ε−z0，Euler 从 t_start 积分到 0；
- CFG：v = v_uncond + s·(v_cond − v_uncond)，s 默认 4–5；
- VAE 归一化：z = (raw − mean)/std（逐通道，`src/yunhui_anime/models/vae.py` 的 16 组常数），
  ComfyUI 侧用原生 VAELoader/VAEDecode，本节点输出已归一化的 latent。

## 验收清单（在目标 GPU 机上执行）

- [ ] 节点包被 ComfyUI 加载，三个节点出现在搜索里；
- [ ] `workflows/t2i.json`、`workflows/i2i.json` 通过 HTTP API 跑通出图；
- [ ] 与 diffusers 参考管线（同权重、同 seed、同 schedule）latent 对拍 max|Δ|<1e-3（bf16 容差）；
- [ ] VAE 归一化对拍：同 latent 解码余弦 ≥ 0.9999；
- [ ] `backend=gguf` 与 `backend=safetensors` 走同一 workflow，通过 GGUF 门禁（§6）；
- [ ] 记录 ComfyUI 版本/commit 于本文件；节点包只在验证过的版本上宣称支持。

## GGUF（comfyui-gguf 融合）

模型可以导出为 **ComfyUI-GGUF 兼容的单文件 .gguf**（GGUF v3 规范，llama.cpp 生态工具可读）：

```bash
python tools/export_gguf.py --ckpt out/run/ckpt-1000 --out YunHui-anime-v0.1-Q8_0.gguf --quant q8_0
# quant 可选: f32 / f16 / q8_0（bf16 权重按 f32 存，GGUF 无原生 bf16）
```

- 配置（DiT/adapter 维度、量化类型、来源 step）写在 GGUF 元数据 KV（`yunhui.*`）里，无外部 json。
- 加载节点：**YunHuiAnimeLoaderGGUF**（与 safetensors 的 YunHuiAnimeLoader 输出类型一致，
  可直接接同一个 YunHuiAnimeSparkEncode + YunHuiAnimeFlowSampler）。
- 与 city96/ComfyUI-GGUF 的融合：
  - 若检测到 ComfyUI-GGUF（`custom_nodes/ComfyUI-GGUF/ops.py`），节点会用其 `GGMLOps`
    做逐层惰性反量化（Q8_0 按需解压，低显存），其 `GGMLTensor` 也可吃 LoRA patch；
  - 未安装时回退为加载时全量反量化（显存占用高一些，数值一致）；
  - 文件本身是标准 GGUF v3：已用 `gguf-py` 的 `GGUFReader` 验证可读（tensor/KV 解析一致）。
- 质量门禁（docs/PLAN.md §6）：
  - Q8_0：tiny 模型端到端 forward 相对误差 **0.67%**（bf16 基线，容差 2%）；逐张量相对误差 ≤ 0.42%。
    2D 权重两个维度都需 %32==0 才走 Q8_0，否则自动回退 F16（如 adaln 的小矩阵）。
  - f16：逐张量相对误差 ≤ 0.15%（近似无损）。
  - **不做** Q4_K_M 的无损失承诺；如需 Q4 由 ComfyUI-GGUF 生态转换，加载可用但不在质量门禁内。

## 当前状态（2026-12-26）

- 节点实现 + T2I/I2I 端到端（tiny dummy 权重）通过；
- `tools/export_comfy.py`：checkpoint → ComfyUI 单文件导出，roundtrip（导出→节点加载）通过；
- 待做：真机（W7900D）加载真实权重实测、city96 GGMLOps 惰性反量化在真机的显存验证、与 diffusers 参考管线的像素级对拍。
