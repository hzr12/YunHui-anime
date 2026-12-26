# YunHui-anime 完整训练方案（v0.1）

> 状态：**设计稿 + 已核实事实**。尚未开始写训练代码、尚未下载模型/数据集、尚未训练。
> 工作目录：`F:\AI\text2img_models`。本机只有 CPU 环境（Ryzen 7 5800H，13.9 GB RAM，torch 2.16.0+cpu，
> 无 NVIDIA 驱动/显卡），所以本机只做方案、轻量单测和 CPU 冒烟；真正的 1.5B 模型训练必须上云/借卡。

## 1. 结论先行

训练一个 **1.5–2B 参数的自研 DiT 去噪器 `YunHui-anime`**，从随机初始化开始训练，只训练它和一个小型
**Text Adapter**；下面的两个大模块**完全冻结**：

- 文生图 / 图生图共用一个去噪器；**图生图默认是 SDEdit 式潜空间图生图**（VAE 编码原图 → 加噪到 strength
  → 用同一个模型重绘），不需要成对数据，也不增加参数。若你要的是"指令编辑 / 参考图一致性"那种真正的成对
  条件模型，见 §2.5 的可选扩展，需要另外的数据和模块。
- 文本端：`XHToken/Spark-X2.6-1.7B`（冻结，2048 维隐状态），后面接一个可训练的 2048→1536 的 Transformer
  Adapter；**Spark 本体一个权重都不更新**。训练和默认导出用 BF16 safetensors；GGUF 作为推理后端，
  默认用 16-bit 的 `Spark-X2.6-1.7B.gguf`，Q8_0 需通过对拍门禁才允许发布，Q4_K_M 不纳入"不降质"承诺。
- 视觉端：`Qwen/Qwen-Image` 的 VAE（冻结，`AutoencoderKLQwenImage`，16 通道，8× 下采样）。
- 训练目标：Rectified Flow / Flow Matching（logit-normal 时间采样 + shift）；优化器 **Muon（隐藏层 2D 权重：attn/cross/mlp/adaln/adapter/time-MLP）+ AdamW（1D 参数 RMSNorm 权重 + patchify/final 小头）** + EMA。
- 资源边界（2026-12-26 用户最终确认）：**只用 AMD Radeon PRO W7900D 48GB（ROCm）**；**55GB RAM**；磁盘为**二选一**：**A = 25GB workspace（关机保留）** 或 **B = 100GB workspace（关机全部清除）**，不会同时拥有；支持分辨率**上限 1024×1024**（宽高均 ≤1024、面积 ≤1024²）。这决定了：全流式数据（不落盘）、在线 VAE 编码、单卡单进程、micro-batch 小、优化器状态要省（§4.5）、**训练的唯一真相源是远端 checkpoint**（§2.6 与 `docs/PERSISTENCE.md`；含 A、B 两套磁盘预算与开机流程）。
- 推理：ComfyUI **自定义节点包**加载（一个 `MODEL`，一个 Spark 文本编码节点，一个流匹配采样节点），
  以及 diffusers 格式导出。**上游 ComfyUI 不认识我们的架构**，所以"支持 ComfyUI 加载"= 安装我们
  提供的节点包后能在 ComfyUI 里搭出文生图和图生图工作流，而不是只把文件丢进原生 Loader 就能用。

## 2. 已核实的事实（决定了方案为什么这样设计）

### 2.1 Spark-X2.6-1.7B

- 官方仓库：[XHToken/Spark-X2.6-1.7B](https://huggingface.co/XHToken/Spark-X2.6-1.7B)（模型卡标
  Apache-2.0）。同一家族的 [Spark-X2.6-1.7B-Base](https://huggingface.co/XHToken/Spark-X2.6-1.7B-Base)
  也存在；用户指定的是 post-trained 版本，默认用它，Base 仅作为后续消融候选。
- 读完其 `config.json` 与 `modeling_spark.py` 后确认：`model_type=spark2_5`，**自定义模型代码**
  （`Spark2_5ForCausalLM`/`Spark2_5Model`），28 层，hidden_size=2048，8 个 Q / 2 个 KV，head_dim=256，
  intermediate_size=6656，vocab=131072；`layer_types` 大多是滑动窗口 512，每第 4 层是全注意力；
  `Spark2_5Model.forward()` 返回 `last_hidden_state`（2048 维，最后一层 RMSNorm 之后）。
  → 它**不是 CLIP/T5/Qwen3 格式**，ComfyUI 原生 CLIPLoader 读不了；必须自定义节点 + 自定义 Adapter；
  不能用 `AutoModelForCausalLM` 的 logits 取代隐状态。
- 官方要求 `transformers==4.57.1`。所有推理/训练环境钉死版本，避免 `modeling_spark.py` 与新版本
  transformers 不兼容。
- 已解析的 revision：主仓库 `68502687140ab16c523253f667bc9c74265da7e0`（获取日期 2026-12-24，写进
  `configs/assets.lock.json`）。文件：`modeling_spark.py`(19 KB)、`configuration_spark.py`(4 KB) 等，
  权重 `model-00001/00002-of-00002.safetensors`（约 3.42 GB，BF16），需要 `trust_remote_code=True`。
- [XHToken/Spark-X2.6-1.7B-GGUF](https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF) 现有 3 个文件：
  `Spark-X2.6-1.7B.gguf` 3,420,932,640 B（≈16 bit/参数，默认全精度档）、
  `Spark-X2.6-1.7B-Q8_0.gguf` 1,820,113,440 B、`Spark-X2.6-1.7B-Q4_K_M.gguf` 1,768,720,512 B。
  GGUF 是 llama.cpp 格式，**不能喂给 transformers**；模型卡称 llama.cpp b10828+ 原生支持 `spark2_5`。
  → 我们做统一的 `SparkBackend.encode() -> [B,L,2048]` 接口：`HFSparkBackend`（safetensors）训练/默认
  推理用；`GGUFSparkBackend`（llama.cpp 逐 token 隐状态）只做推理，并与前者逐 token 对拍。
- **重要**：量化本身有误差，不能口头保证"和 safetensors 完全等价"。见 §6 的量化发布门禁。

### 2.2 Qwen-Image VAE

- 来源：[Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) 的 `vae/` 目录
  （`config.json` + `diffusion_pytorch_model.safetensors`，253,806,966 B）。Anima 仓库也单独提供
  ComfyUI 直用的 [qwen_image_vae.safetensors](https://huggingface.co/circlestone-labs/Anima/blob/main/split_files/vae/qwen_image_vae.safetensors)（253,806,246 B）——**只用它做
  ComfyUI 侧同权重验证，不参与训练**。
- 读 `vae/config.json` 确认：`_class_name=AutoencoderKLQwenImage`、`z_dim=16`、
  `dim_mult=[1,2,4,4]`（3 次 ×2 下采样 = **8× 压缩**）、`base_dim=96`、`num_res_blocks=2`、带
  `latents_mean[16]` / `latents_std[16]` 逐通道归一化参数。编码后做 `(z - mean) / std`，解码前逆变换。
- 它本质是带时间维的 VAE；图像训练用单帧（T=1），沿用其 mean/std 固定值，**不重新训练/不量化 VAE**。
- diffusers 的 `AutoencoderKLQwenImage` 原生支持；ComfyUI 核心 VAELoader 支持 Qwen-Image VAE
  （`qwen_image_vae.safetensors`）。两边都要用固定随机输入做 encode/decode 数值对拍，防止归一化处理不一致。

### 2.3 网上已有模型的做法（参考，不复制权重）

- [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)：约 2B 的动漫文生图模型，
  Qwen-Image VAE + 双文本编码器（Qwen3-0.6B + T5-XXL），基于 Cosmos-Predict2 的 DiT，原生进 ComfyUI。
  它证明了"Qwen VAE + LLM 特征 + 自训 DiT + 自定义文本接入"这条路线能出好效果；但它用非商用许可，
  **我们不加载、不继承它的任何权重**，只参考其数据/提示词/训练超参经验（标签+自然语言混合、tag dropout、
  CFG 4–5、约 30–50 步等）。
- ComfyUI 的 `comfy/model_detection.py` / `comfy/supported_models.py` 里能看到 Anima 是靠 key
  `blocks.0.mlp.layer1.weight` + `llm_adapter.blocks.0.cross_attn.q_proj.weight` 才被识别的。
  我们的 key 和架构不同，所以必须走自己的节点包（不能指望被原生识别）。
- 网络：直接访问 GitHub raw 在这台机器上 TLS 失败（schannel 吊销检查错误），`gh-proxy.com/<原 URL>`
  可以取到 raw 文件（已用它下载 ComfyUI 参考源码到 `reference_downloads/`），codeload 直连很慢。
  **代码层面绝不依赖镜像站**：源码都是小文件、已在本地；训练代码不会在运行时去 GitHub 拉东西。

### 2.4 本机/数据现实

- 本机无 CUDA（`torch.cuda.is_available() == False`），13.9 GB 内存，无 diffusers/transformers/accelerate。
  所以本机只能验证：模型结构参数量、shape、单测、随机权重/极小玩具模型的 CPU 冒烟；**不能验证收敛质量，
  也不能跑真实 1.5B 训练**。云端训练卡见 §2.5（已最终定为单卡 AMD W7900D 48GB）。
- 数据集仅做了元数据核查，**没有下载任何图片/标注**；详见 §3。

### 2.5 已确认的训练硬件（2026-12-26 最终：只用 AMD W7900D）

**最终决定（2026-12-26 用户）：用 AMD，不用 A100。规格：Radeon PRO W7900D 48GB VRAM（ROCm）、
55GB RAM；磁盘两种配置二选一：A = 25GB workspace（关机保留，当前全空） / B = 100GB workspace（关机全部清除）。**
（用户明确："只有25可保留和100不保留两种配置，没组合"——所以本方案不再写"25+100 同时拥有"的任何预算。）
A100 的实测只有历史记录作用；带宽实测也表明 A100 实例出口只有 1.7–3.25 MB/s，而 AMD 有 4 并发 225.7 MB/s。
下面的 §4.4/§5/§9 按单卡 AMD 改写。要点：

- **显存账（已按 Muon 重算，详见 §4.5）**：1.604B 可训练参数 → bf16 参数 3.2GB + bf16 梯度 3.2GB +
  优化器：**Muon(2D 权重，含 attn/cross/mlp/adaln/adapter/time-MLP) bf16 momentum ≈3.21GB**，
  **AdamW 只接 1D 参数与 patchify/final 小头（合计约 0.4M 参数，fp32 m,v ≈0.005GB）**，
  参数+梯度+优化器合计 **9.63GB**（原 AdamW bf16 参数 + fp32 m,v 方案 19.25GB，省约 9.6GB）。
  再加冻结的 Spark bf16 3.42GB、VAE 0.25GB、context 1GB、余量 1.5GB → 固定项约 **15.8GB**；
  gradient checkpointing 开时 1024px 单样本激活估计 1–3GB → 实际预期 **17–20GB**，40GB 卡富余。
  "可训练参数 1.5–2B"的目标保持不变。单卡下靠：gradient checkpointing、冻结底模不建优化器状态、
  优化器只包可训练参数、按 token 数控 micro-batch、EMA 放 CPU。
- **不用 FSDP**（只对多卡有意义）。**不用 DeepSpeed**（ROCm 上不稳）。用原生 PyTorch 单卡训练循环，
  `torch.autocast` + `GradScaler`（或 bf16 不需要 scaler），`torch.compile` 可选且默认关闭
  （ROCm/Triton 兼容性未知）。
- **A100 40GB**：BF16 硬件支持，`torch.cuda.amp`，SDPA 可用（Ampere 有 flash/mem-efficient 内核）。
  注意 40GB 是 SXM/PCIe 版本差异不大；bf16 精度为本方案默认。
- **W7900D 48GB（RDNA3，gfx1100）**：官方规格页（AMD 中文站，2026-12-25 读取）给出：RDNA 3、96 CU、
  6144 流处理器、48 GB GDDR6、384-bit、**864 GB/s** 带宽、**FP32 53 TFLOPS**、**FP16 矩阵 106 TFLOPS**、
  INT8 矩阵 106 TOPS、TBP 295 W；OS 支持列了 Windows 10/11 与 Linux x86-64。**官方规格未列 BF16 矩阵峰值**，
  所以必须实测。
  走 **ROCm/Linux**（本机 Windows + 核显的 torch 是 CPU-only，不代表云机能用）。AMD 侧**必须使用 Linux +
  ROCm 版 PyTorch**，第一天用 `scripts/probe_env.py` 实测：`torch.cuda.is_available()` 在 ROCm 上同样为
  True（PyTorch 用 `cuda` 设备名）、`torch.cuda.is_bf16_supported()`、`F.scaled_dot_product_attention` 的
  flash/mem-efficient 后端是否可用、真实显存、以及 1.6B 玩具步 tok/s。`bitsandbytes`/`xformers` **不作为依赖**
  （换成 torch 自带 SDPA 和标准 AdamW）。`torch.cuda.get_device_name(0)` 应显示 Radeon PRO W7900。
  ROCm 上 `torch.optim.Muon` 的 NS 内部 bf16 矩阵乘需实测是否正常；若 fp16 路径可用但 bf16 不行，Muon 需在
  ROCm 上降级处理（例如 Muon 用 fp32 参数组，见 §4.5 最后一行）。
  BF16 在 RDNA3 上是否原生/模拟由 ROCm 版本决定：不稳定就降为 `fp16`+loss scaling，**amp_dtype 是配置项**
  （`bf16|fp16`）。
- **相对 A100 的速度预期**：A100 40GB 的 BF16 矩阵峰值 312 TFLOPS；W7900D 的 FP16 矩阵峰值 106 TFLOPS
  （FP32 向量也只有 53 TFLOPS，显存带宽 A100 40GB 约 1.5 TB/s 级、W7900D 864 GB/s）。即使同 MFU，
  W7900D 约只有 A100 的 **1/3 左右**；加上 ROCm 上 SDPA/编译链的不确定性，这就是为什么必须先在真机测
  一个步的 tok/s，再决定用哪张卡。**不要在没实测前假设"AMD 48GB 更大所以更快"。**
- **CAUTION**：如果 W7900D 的 ROCm 环境连 SDPA 都跑不起来，或者 BF16 性能很差，会显著拖慢训练；这要在
  写代码前用 `probe_env.py` 在真机上先探明。
- **Unsloth/FlashAttention-2/DeepSpeed 等第三方 CUDA 专属库不作为依赖**；所有代码只用 PyTorch
  + transformers（Spark）+ diffusers（VAE）的通用 API。
- **训练速度现实**：单卡 A100 40G 约为 8×A100 慢 8 倍；W7900D 的 FP16 矩阵峰值（106 TFLOPS）约为
  A100 BF16（312 TFLOPS）的 1/3。从零训到可用在单卡上要按**周/月**计，甚至不现实；所以计划必须接受
  "先做 S1 过拟合 → S2 256px 小规模"，不能承诺一次到位 S4。详见 §5。
- **主机资源（2026-12-26 最终，AMD 那台）**：**55GB RAM + 磁盘二选一**：
  **A = 25GB workspace（关机保留）**，或 **B = 100GB workspace（关机全部清除）**。两者不同时存在。
  "图像最大到 1024×1024"也确认。对方案的影响：
  - **两种配置都装不下数据集**（20M 图源约 4.53TB，平均 292KB/图；25GB 只够 ~8.6 万张，100GB ~34 万张）。
    训练**纯流式**：`HF_ENDPOINT=https://hf-mirror.com` + HTTP Range 逐 tar 读，边读边用；不预下载、不缓存全量图片/潜变量。
    **多连接**：AMD 平台单连接 46.6 MB/s、**4 并发 225.7 MB/s（1.8 Gbps）→ 774 img/s → 整库 4.53TB 仅 5.6 h**；
    单流会浪费 4.8 倍带宽。测速 `tools/bandwidth_test.py`（默认绕过 http(s)_proxy），读数见 `docs/BANDWIDTH_REPORT.md`。
    **带宽不是 AMD 的瓶颈，算力才是**（约 A100 的 1/3）。
  - **环境（2026-12-26 云机实测）**：python 3.12.3（/opt/venv）| **torch 2.12.0+rocm7.14.1**（不是 2.10；镜像自带、
    不占 workspace）| cuda(ROCm) avail=True | device=AMD Radeon Pro W7900D | **bf16 supported=True** | 47GB VRAM |
    HF_ENDPOINT 已设 https://hf-mirror.com | torch.optim.Muon 存在。
    镜像**已有**：torch 2.12+rocm、transformers **5.22.2**（太新 → 必须降 4.57.1）、huggingface_hub **2.4.0**（太新 → 0.36.2）、
    tokenizers **0.23.3**（太新 → 0.22.2）、safetensors 0.8.0、numpy 2.5.2、pillow 12.3.0、pyyaml、tqdm、psutil、
    requests、fsspec 2026.4.0、aiohttp、einops、pytest 9.1.1。
    **缺**：diffusers、datasets、pyarrow（以及 accelerate/gguf 可选）。
    动作：勿动 torch；`pip install --no-deps` 把 transformers/hub/tokenizers 降到钉版并装 diffusers==0.36.0、datasets==5.0.1、
    pyarrow==21.0.0（详见 `requirements.txt` 头部，它有完整命令与传递依赖）。装完 `python tools/check_env.py`。
  - **配置 A（25GB 保留，推荐）**：代码/日志 0.3 + 小包/依赖 ~2 + Spark 3.43 + VAE 0.25 + **1 份 resume 9.65**
    = **~15.6GB**，余 ~9.4。放不下 GGUF 对拍(3.42GB) 与第二份 resume；写新的前必须先上传校验旧的、再删旧的
    （或 checkpoint 完全不留本地，始终从远端拉）。`/tmp`、`/root/.cache` 是否计入 25GB 配额待确认（若计入，用
    `--no-cache-dir` 或重定向 `TMPDIR/HF_HOME/PIP_CACHE_DIR`）。
  - **配置 B（100GB 临时，关机全清）**：小包/pip 缓存 2–4（ROCm/torch 由镜像自带，0）、Spark+VAE 3.7、GGUF 3.42、
    checkpoint 临时 20、数据缓冲 4–8、VAE debug ≤1、日志/样例 2 → **~50–55GB**（余 45+）。**全部可重建**：每次开机
    `bootstrap.sh` 装小包、设 `HF_ENDPOINT` 下权重、从远端拉 latest checkpoint（~9.7GB/43s @225MB/s）、再训。
    `TMPDIR/HF_HOME/TORCH_HOME/PIP_CACHE_DIR` 都可指在 100GB 内。**绝不把唯一一份放这里**。
  - **内存 55GB**：Spark 3.42GB、VAE 0.25GB 在 GPU 上，CPU 侧只装 tokenizer / 数据解码 buffer；
    `num_workers` ≤ 2、prefetch_factor=2；不要全量读 metadata parquet（4.1GB 也别整读）。
  - 训练配置里 `max_side=1024`、`max_pixels=1024*1024` 硬上限（过滤 + collator 断言）。

### 2.6 断电即清空 → 训练状态怎么不丢（详见 `docs/PERSISTENCE.md`）

**核心：唯一真相源 = 远端对象存储里的 checkpoint + manifest；本地/临时盘只是缓存。**

- **保存**：每 N 步（建议 500 步或 20 分钟，先到为准）在本地临时目录写出
  `ckpt-{step}/`：model.safetensors（bf16，3.21GB）+ optimizer_muon（3.21GB）+ 小 AdamW 组 + EMA（3.21GB）
  + `trainer_state.json`（step/epoch/lr/rng/data cursor/config hash）+ `meta.json`（每文件 sha256）→ 合计 ~9.7GB。
  `fsync` + `os.replace` 原子落盘 → **异步上传**（`rclone copy` 或云厂商 CLI，4 传输并发，校验和）→
  **读回远端 sha256 校验通过** → 更新远端 `latest.json` → 才允许删除上一个本地 checkpoint。
- **恢复**：新机器跑 `bootstrap.sh`（或 `--resume auto`）：装 ROCm torch 环境 → 设置 `HF_ENDPOINT` 下载
  Spark/VAE（固定 revision+sha）→ 读远端 `latest.json` → 拉那份 `ckpt-{step}` → 逐文件校验 sha256
  （坏一个就回退上一个 step）→ `trainer_state` 恢复 step/lr/rng/data cursor → 继续训练。
- **丢失窗口 = 最后一次成功上传之后的步数**（每 20 分钟保存 + 上传耗时 ≈ 50s–8min，视上传带宽）。
  需要先测**上传**速度（下载已测 225.7MB/s，上传没测）。
- **优先级**：model > optimizer_muon（不传 = 动量清零续训，可接受但会抖）> EMA（可以每 2 个保存点传一次）。
- **持久化后端可插拔**：`local_dir | s3(oss/cos/minio) | modelscope`；要你确认用哪个 + 上传速度。
  磁盘只有两种二选一：A=25GB 关机保留（可省掉开机重建），B=100GB 关机全清（每次开机 bootstrap 重建）——
  两种下 checkpoint 真相源都是远端。**选 A 还是 B** 请你定（推荐 A）。
- 进程退出钩子：`atexit`/SIGTERM handler 先 `sync_now --wait` 做一次同步上传。

## 3. 数据方案：注册表 + 流式下载 + 运行时清洗

用户要求"有清洗过的就不预下载，训练时在代码里下载"。因此：**本仓库不放图片、不预缓存数据集**，
只放一个 `configs/datasets/*.yaml` 注册表；数据集在 `DataLoader` 初始化时由代码流式拉取（HF
`datasets.load_dataset(..., streaming=True)`；ModelScope WebDataset 用分片 URL / `WebDataset` 流式读），
断点续训用 HF streaming 的 state_dict 或按 shard 偏移恢复。

### 3.1 调研到的候选（仅核实元数据，未下载内容）

| 数据集 | 许可（卡片声明） | 规模/内容（已核实） | 判断 |
|---|---|---|---|
| [alfredplpl/anime-with-caption-cc0](https://huggingface.co/datasets/alfredplpl/anime-with-caption-cc0) | CC0-1.0 | 15,000 图 + `phi3_caption`/`phi3_caption_ja`/`prompt`；train parquet 42 分片共 20.9 GB | **首选小规模基线**：许可最干净、自包含、英日双语；规模只够过拟合/冒烟和 Stage 1 起步 |
| [none-yet/anime-captions](https://huggingface.co/datasets/none-yet/anime-captions) | 未声明 | 337,038 对 image+text，64 个 parquet 共 31.6 GB，高分辨率/漫画 | 可用作候选，但**无许可证→默认不可启用**，需要人工确认 |
| [CaptionEmporium/anime-caption-danbooru-2021-sfw-5m-hq](https://huggingface.co/datasets/CaptionEmporium/anime-caption-danbooru-2021-sfw-5m-hq) | CC-BY-SA-4.0 | 1.43M 张 SFW Danbooru-2021 图的 5.71M 条英文说明（1.48 GB jsonl.gz）；**仓库只有说明，不含图片** | 优质说明源，但必须另配图片源，不能单独训练 |
| [KBlueLeaf/danbooru-8M-qwen3.5-caption](https://huggingface.co/datasets/KBlueLeaf/danbooru-8M-qwen3.5-caption) | Apache-2.0 | 单个 `danbooru.db`（10.4 GB）说明库，图片不在仓库 | 只做说明源/标签源 |
| [quarterturn/danbooru-1024-eq-captioned](https://huggingface.co/datasets/quarterturn/danbooru-1024-eq-captioned) | CC-BY-SA-4.0 | 59,495 张 1024px e/q 分级图 + 详细 JSON 说明（含露骨/敏感内容） | 用户已确认训练 NSFW，**归入 NSFW 桶候选**（须过 §3.5 安全过滤与 §3.3 审计）；说明质量高 |
| [aipracticecafe/curated-danbooru-2026](https://huggingface.co/datasets/aipracticecafe/curated-danbooru-2026) | Apache-2.0 | 1 GB 级 parquet，tabular 元数据（标签/艺术家/角色等），无图片 | 标签/分层采样的元数据源 |
| [nyanko-devs/danbooru2026](https://huggingface.co/datasets/nyanko-devs/danbooru2026) | MIT | 卡片称 >10M 图，目录有 `metadata/`、`original/`，WIP | 规模最大但需要看实际文件与版权风险，不能直接当"已清洗" |
| [ModelScope leafmoone/webdataset_danbooru_v3](https://www.modelscope.cn/datasets/leafmoone/webdataset_danbooru_v3) | 上传者标 Apache-2.0 | WebDataset 分片；含 danbooru、anime_pictures、konachan、yande、zerochan_nl 等子集；描述称 danbooru 子集带修正说明；API 的 StorageSize≈51.9 TB | **候选主训练源**，需要确认具体子集体积、抽样检查和上游图片版权；只流式读用到的分片 |
| [deepghs/anime_dbrating](https://www.modelscope.cn/datasets/deepghs/anime_dbrating) | CC-BY-4.0 | 四个分级 zip（general/sensitive/questionable/explicit，各 14–19 GB） | 分级过滤辅助，不是图文对 |

**结论**：没有发现"规模大 + 自带图片 + 许可明确 + 真正清洗过"四者兼备且可直接信任的单一数据集。
方案用"默认白名单 + 运行时过滤"兜底：先用 CC0 那个 15k 数据集做全链路验证；正式训练按 §3.5 的配额表
凑 15M SFW + 5M NSFW。任何源启用前必须先过 §3.3 审计，不能把 15k 跑出来当"从零训练完成"。

### 3.5 数据配额（用户 2026-12-25 确认）与实测缺口

**目标：SFW 15,000,000 张 + NSFW 5,000,000 张 = 20,000,000 张**（混合比 75:25）。
2026-12-25 用 `tools/count_remote_parquet.py` 对**官方完整 metadata parquet** 只读 rating 列做了全量统计
（HTTP Range 分片读取，没下载图片；hf-mirror 镜像可读；结果存 `reference_downloads/rating_count_*.txt`）：

| 数据源 | 总行数 | general | sensitive | questionable | explicit | SFW(g+s) | NSFW(q+e) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [nyanko-devs/danbooru2026](https://huggingface.co/datasets/nyanko-devs/danbooru2026)（1000 个 tar，WebP，最大 4MP，已解码/去动画） | 11,740,666 | 4,227,975 | 5,133,307 | 1,196,980 | 1,182,404 | **9,361,282** | **2,379,384** |
| [nyanko-devs/gelbooru2026](https://huggingface.co/datasets/nyanko-devs/gelbooru2026)（1000 个 tar，WebP q95，**已与 danbooru2026 做精确内容去重**：排除 9,976,017 候选） | 3,784,478（含 2 行旧值 `safe`） | 712,253 | 932,326 | 597,891 | 1,542,006 | **1,644,579** | **2,139,897** |
| **两源合计** | **15,525,142**（+2 `safe`） | 4,940,228 | 6,065,633 | 1,794,871 | 2,724,410 | **11,005,861** | **4,519,281** |
| 目标 | — | — | — | — | — | 15,000,000 | 5,000,000 |
| **还差** | — | — | — | — | — | **−3,994,139** | **−480,719** |

（gelbooru 还有 2 行 `safe` 旧值，已从四档统计外单列；danbooru 的 `s`=`sensitive` 计入 SFW 是按
"敏感但非色情" 的常见口径，若你要更严格 SFW=g 口径见下。）

- **单靠这两套最新、最大、许可标注为 MIT 的 booru 数据集：SFW 还差约 400 万张，NSFW 还差约 48 万张**，
  达不到 15M+5M。这不是配置问题，是公开可得数据的客观缺口。要么补数据源，要么接受缩量。
- **访问约束（2026-12-26 用户确认）：云机上 `huggingface.co` 访问不通，只能走 `hf-mirror.com`。**
  已实测：hf-mirror 对**非 gated** 文件的 Range 请求返回 206（danbooru2026、danbooru2024-sfw 的 tar 都能读）；
  对 **gated** 数据集（deepghs/sankaku_full 等）返回 403 `GatedRepo`，即"不在授权名单里"。
  所以下列那个"用 HF token 同意 gated 条款"的选项在当前云环境**行不通**（机器上不了 huggingface.co，
  无法登录接受条款；即使拿到 token，镜像也不认）。**当前可用的源只有非 gated 的**：
  `nyanko-devs/danbooru2026`、`nyanko-devs/gelbooru2026`、`deepghs/danbooru2024-sfw`、`quarterturn/...`、
  `alfredplpl/anime-with-caption-cc0` 等，以及 ModelScope 上的 `leafmoone/webdataset_danbooru_v3`。
  能在别处（例如你自己的电脑）访问 huggingface.co 时，可以人工接受 gated 条款并下载/转存，但这不是云机自动可做的。
- 缺口补充候选（**未核实总量，且部分需要 HF token 同意 gated 条款**）：
  - [deepghs/danbooru2024-sfw](https://huggingface.co/datasets/deepghs/danbooru2024-sfw)：metadata 已可读，
    6,457,843 行（全 SFW，另有 7 个 row group 的 metadata.parquet，5.5 GB），是现成的 SFW 大补丁；
    **但 Danbooru2024 与 Danbooru2026 有大量重叠**，必须按图像内容哈希对 2026 去重后才计数，实际净增量待测。
  - `deepghs/{gelbooru_full,sankaku_full,yande_full,konachan_full,anime_pictures_full,zerochan_full}`：
    本次读取 parquet 时返回 401/403（gated 或需登录）。**但在云机只能访问 hf-mirror、且镜像对 gated 返回 403
    `GatedRepo` 的现状下，这些 gated 源当前不可用**；除非你在能访问 huggingface.co 的机器上人工接受条款并转存。
  - [ModelScope leafmoone/webdataset_danbooru_v3](https://www.modelscope.cn/datasets/leafmoone/webdataset_danbooru_v3)：
    约 51.9 TB 的 WebDataset（danbooru 6.1 TB、yande 4.6 TB、zerochan 5.4 TB 等，整个仓库 5000 个 blob
    的分页统计）；**各子集间重叠和分级不明**，要用只能做补充池 + 全局去重。
  - KBlueLeaf/danbooru-8M-qwen3.5-caption（10.4 GB 说明库，Apache-2.0）：只补说明、不补图。
- **推荐**：① 先上 danbooru2026 + gelbooru2026 共 15.5M 图；② 用 danbooru2024-sfw 去重后补 SFW 缺口
  （预计可补上大部分）；③ NSFW 缺口（48 万）极小，用是否接受缩量到 4.5M 或补一个 gated 源都行；
  ④ **别为了凑数把重复/低质图硬塞进来**，去重后的净计数才算配额，凑不够就如实记录实际数。
- **内容分桶与混合**（建议而非最终值）：
  - `general`（最干净）与 `sensitive` 混为 SFW 桶；`questionable`、`explicit` 为 NSFW 桶。
  - 训练早段（S2 256px）从整体 75/25 采样的固定子集起步；可直接用同一批数据，不另造数据。
  - 两份数据的天然占比是 NSFW 4.52M /（11.0M+4.52M）= 29.1%，接近但**高于** 25%。要得到 75:25，
    应把 NSFW 的 per-sample 权重设为 SFW 的 **0.811 倍**（4.52·x / (11.0 + 4.52·x) = 0.25 → x≈0.811），
    而不是"上采样 NSFW"；若后续用 danbooru2024-sfw 把 SFW 补到 15M 且 NSFW 仍是 4.52M，则权重比
    `w_nsfw/w_sfw = (15/4.52)/3 ≈ 1.106`（略微上采样 NSFW）。补到 15M+5M 后就是自然 3:1。
    两种做法都要在训练配置里写死 `sfw_weight/nsfw_weight` 并把实际值写进 run manifest。
  - 每条样本的 caption 前保留 rating 前缀的约定（例如 SFW 桶用 `safe`，NSFW 桶按 Danbooru 标签 `rating:...`
    在训练前映射成固定词），不要让模型靠运气学"这个提示会出什么"。**不要**把 `rating:explicit` 当普通质量
    标签；它是内容类别条件，和 SFW/NSFW 桶、CFG 无关。
- **NSFW 桶的硬性安全过滤（不做就不启用 NSFW）**：
  1. 排除任何涉及未成年人的性化内容：过滤年龄/幼态相关标签（`loli`、`shota`、`child`、`toddler`、
     `underage`、`young`、`elementary_school` 等词族）以及 `1girl`/`1boy` 与上述词共现的样本；
  2. 用独立的儿童安全图像分类器/哈希库（如 PhotoDNA 类商业库或公开的 CSAM 匹配 hash 集，需合法授权）
     对 NSFW 桶做二次扫描，命中即整条剔除；
  3. 只保留 `rating in {questionable, explicit}` 且**非 `general/sensitive`**；年龄不确定的一律 drop；
  4. 过滤结果、drop 率、按来源统计写入 `docs/DATASETS.md`；任何一步没跑通，NSFW 桶标 `blocked`。
  5. 合规：20M 图的版权仍属原作者（booru 的 MIT 只覆盖元数据/打包）；默认仅研究/非商用；对外发布
     模型前需过 §9 的合规确认，不公开传播数据。
- **配额验收（训练前硬门禁）**：训练配置里一个 `quota` 段，写明 `sfw_target=15000000`、`nsfw_target=5000000`、
  `sfw_actual`、`nsfw_actual`、`dedupe` 后的净计数；`main` 启动时打印并写进 run manifest；
  实际 < 目标时**不自动补假数据**，要么停下向你确认，要么在 manifest 里记 `shortfall` 后按实际数训练。
- 本轮已完成：读取了两套大源的完整 rating 统计、metadata 行数和图片组织（danbooru2026: 1000 个
  `original/data-XXXX.tar`，每 tar ~3.7 GB；gelbooru2026: 1000 个 tar ~1.05 GB；两者 WebP、无动画）。
  **未下载任何图片/tar。**

### 3.2 统一样本格式（训练时生成，写入本地缓存/日志，不提交仓库）

```json
{
  "id": "huggingface:alfredplpl/anime-with-caption-cc0:train:000123",
  "source": "alfredplpl/anime-with-caption-cc0",
  "split": "train",
  "image": {"repo": "alfredplpl/anime-with-caption-cc0", "path": "data/train-00000-of-00042.parquet", "row": 123, "sha256": "..."},
  "caption": "An anime-style illustration of ...",
  "tags": ["1girl", "smile", "..."] ,
  "width": 768, "height": 1024,
  "rating": "safe",
  "license": "CC0-1.0",
  "provenance": {"revision": "<commit>", "captured_at": "..."}
}
```

- 划分：按 `sha256(source + id)` 做确定性 99.5/0.5 划分，验证集 id 列表落盘，保证不泄漏。
- 说明清洗：Unicode 规范化、去控制字符、长度 8–120 词过滤、连续重复/乱码检测、标记"一句话+大量水词"为可疑；
  Danbooru 标签统一 `_`→空格、小写、去重、保序；艺术家标签 `@artist`；质量/年份/安全标签按 Anima 经验
  放在最前；**自然语言说明与标签列表按样本随机混合**（约 60% 自然语言、20% 纯标签、20% 混合），
  标签随机 dropout 10–25% 作为数据增广。
- **内容口径（2026-12-25 用户确认：SFW + NSFW 都训练）**：SFW = `general + sensitive`，
  NSFW = `questionable + explicit`（Danbooru 四档标签）。原"默认只收 general/sensitive"的设定作废；
  改为按 §3.5 的分桶注册表、两套独立过滤规则，且 NSFW 桶必须过 §3.5 的硬性安全过滤才允许进入训练。
  未提供 rating 的源必须先跑分级器或排除。
- 去重：先对图片字节 SHA-256，再用 dHash 做近似去重（滚动 Bloom/集合，按 10 万级分片持久化）；
  只在图像解码前做，避免浪费。过滤：最短边 ≥ 320、宽高比 0.25–4.0、解码失败丢弃、单色/极小图丢弃。
- 图像预处理：EXIF 校正 → RGB → 高质量缩放（Lanczos 到目标桶，**分辨率上限 1024×1024，宽高均 ≤1024、
  面积 ≤1024²**）→ VAE 编码（仅在线，不落盘）。超限的图按 §2.5 的 `max_side=1024 / max_pixels=1024**2` 过滤或等比缩小。

### 3.3 "清洗过"的核实门槛（任何源启用前）

1. 人工读 README + 抽样 100 条样本（图片+说明）检查质量与内容分级；
2. 记录许可证与上游图片版权风险，数据集卡片标 Apache-2.0 不等于上传者真的有权重新分发；
3. 样本量、分辨率分布、说明语言分布、rating 分布写入 `docs/datasets/<source>.md`；
4. 未过门槛的源在 registry 里 `enabled: false`，数据加载器硬性拒绝，不会误用。

### 3.4 数据加载器

- 单卡、单进程，无 rank 切分；`num_workers` **≤ 2**、`prefetch_factor=2`（55GB RAM）；用 `webdataset`（tar 分片）
  或 HF `datasets` 流式；失败重试 + 跳过坏样本（计数入日志）。可选的在线随机顺序 / 固定 seed 轮换。
- Collator：文本 token ids 做 bucketed padding（64/128 两档），图像按分辨率桶 batch（不跨桶混 batch）；
  返回 `input_ids, attn_mask, pixel_values`。**分辨率上限硬约束**：宽高均 ≤ 1024 且 宽×高 ≤ 1024²，
  桶边长取 16 的倍数（VAE 8× × patch 2）；超过的图先等比缩到 1024² 内再进桶。
- **不做全量预计算**（25GB 盘放不下：1024px 潜变量 512 KB/张，20M 张=10.5TB）。默认在线冻结 VAE 编码
  （no_grad，编码完 `.detach()` 并释放原图）；调试子集 ≤1000 张可写 `data/latents_debug/`（≤0.5GB）。
  文本说明**不预计算**（在线冻结 Spark 前向，GPU 约 3.4GB bf16，用完即释放）。

## 4. YunHui-anime 模型设计

### 4.1 总览

```
caption → tokenizer (Spark, 固定模板) → Spark-X2.6-1.7B (frozen, BF16; safetensors/GGUF)
              → hidden[L,2048] → SparkTextAdapter (trainable, ~85–90M) → context[L,1536]
                                                                              │ cross-attention
ε~N(0,I), t~logit-normal(shift)                                               ▼
x_t = (1−t)·z0 + t·ε  ─────────────►  YunHui-anime DiT (trainable, ≤~1.5B) ─► v̂
image → Qwen-Image VAE (frozen) → z0[16,H/8,W/8] → 逐通道 (z−mean)/std ─────┘
Loss = E[ w(t)·||v̂ − (ε − z0)||² ]，10% 样本把文本条件替换为空说明（CFG dropout）。
```

- **不训练** Spark、VAE；不把 Spark 放进优化器/EMA/checkpoint 的可训练部分；训练时要求它们的参数
  `requires_grad=False` 且用断言锁定（防止误训导致质量下降）。
- 从零初始化：DiT 和 Adapter 都是随机初始化；没有加载 Anima/Cosmos 的任何权重。

### 4.2 YunHui-anime DiT 配置（默认）

| 项 | 值 |
|---|---|
| 输入 | 潜变量 `[B,16,H/8,W/8]`（Qwen VAE 无偏置/归一化已在外面做） |
| patchify | 2×2，patch 通道 16×4=64；图像边长为 16 的倍数 |
| 宽度 D | 1536；28–30 层 Transformer Block（以实测参数量调整） |
| 注意力 | 24 头，head_dim 64；自注意力 + 对文本的 cross-attention；QK RMSNorm；**2D RoPE**（支持变分辨率/宽高比） |
| MLP | SwiGLU，隐藏宽 6144 |
| 条件 | 时间步：sinusoidal → MLP → AdaLN-Zero（低秩投影 D→256→6D，控制参数量）；文本：cross-attn K/V（带 padding mask） |
| 输出 | 线性层到 2×2×16=64 维，得到速度场 v̂（与潜变量同形） |
| 文本 Adapter | 2 层 Transformer Encoder（宽 2048，8 头，SwiGLU 4096）+ LayerNorm + Linear 2048→1536，约 85–90M 参数；有 padding mask；不含位置编码（上下文不依赖顺序位置，Spark 隐状态已含顺序） |
| 参数量验收 | `tools/count_params.py` 断言 `1.5e9 ≤ 总可训练参数 ≤ 2.0e9`（含 Adapter；不含冻结 TE/VAE）。预期约 1.6B，最终以脚本实测为准 |
| 数据类型 | 训练 BF16 参数/梯度 + **Muon bf16 momentum + AdamW(小参数组) fp32 m,v**（无 fp32 master，见 §4.5）；推理 BF16，支持 FP16 变体但需过质量门禁 |

> 说明：用户口中"UNet"在这里落地为 **Transformer 去噪器（DiT）**。原因是文本是 LLM 的 token 序列，
> cross-attention + DiT 更自然，也是 Anima 等同类模型的主流做法；它仍是单文件 `.safetensors` 的"UNet
> 角色"模型。如果坚持卷积 UNet，需要换架构，参数量和显存都在同一量级但文本融合方式不同，请把它当作一个
> 明确的改型选择。

### 4.3 训练目标与采样（flow matching）

- z0 = `(VAE.encode(I).latent - latents_mean) / latents_std`；VAE 只做前向、无梯度。
- 采样 ε~N(0,I)、t~LogitNormal(0,1)；按分辨率做时间步 shift：`t' = s·t/(1+(s−1)·t)`，默认 s=3
  （Anima/ComfyUI 的 sampling shift 也是 3，便于吸收高分辨率数据）。
- `x_t = (1−t')z0 + t'ε`；目标 `u = ε − z0`；MSE 加权（默认权重 1，保留 w(t) 接口）。不预测 x0，
  不做 v-pred 混合；后续若要改 v-pred/ε 只改 loss 与 sampler 配置。
- 推理：以 `x_{t=1}=ε` 起步（纯噪声）或 I2I 从 `x_{t_start}` 起步，用 Euler（固定 N=30–50 步，
  `steps` 可配）从 t=1→0 积分；CFG：uncond 用空说明的 Adapter 输出（训练时已 drop 10%），
  guidance 4–5 起步。无蒸馏时不要在 T2I 里混 CFG=1。
- 时间步 shift 与 sampler 公式写进 `src/.../scheduler.py` 单测，避免训练/推理不一致。

### 4.4 训练超参基线

| 项 | 值 |
|---|---|
| 优化器 | **Muon（全部 2D 权重：attn/cross/mlp/adaln/adapter/time-MLP；lr 0.02、momentum 0.95、nesterov、wd 0.1、`adjust_lr_fn='match_rms_adamw'`、ns_steps=5）** + **AdamW（1D 参数 RMSNorm 权重 + patchify/final 小头；β=(0.9,0.95)、wd=0.01、lr 1e-4）**；全局 grad clip 1.0；用 `torch.optim.Muon`（PyTorch ≥2.9 自带，无需第三方） |
| LR | Muon 峰值 0.02（按 `match_rms_adamw` 自动换算，等效 AdamW 的 1e-4 量级）；Adapter 的 2D 可单设 0.01，AdamW 组 1e-4；warmup 1000–2000 步，cosine→0；若发散先降 Muon 到 5e-3 |
| Batch | **单卡**：micro-batch 按 token 数，起点 512 token；256px /micro-batch 2，512px/1，1024px/1（4096 token，先 probe）。**有效 batch ≥64（256px 建议 ≥128）再 step**——因 Muon 的 Newton-Schulz 开销按 step 计（§4.5）。梯度累积 32–128 样本 |
| 精度/并行 | **单卡，无 FSDP/DeepSpeed/torchrun**；`torch.autocast(amp_dtype)`：A100 默认 `bf16`；W7900D 先 `probe_env.py` 实测，稳定则 bf16，否则 `fp16`+GradScaler；gradient checkpointing **默认开启**；`torch.compile` 默认关闭、可选；**参数/梯度 bf16，Muon momentum bf16（跟随 grad），AdamW 小组 fp32 m,v，无 fp32 master**（§4.5 的账） |
| EMA | decay 0.999（启动后），只对可训练参数；**EMA shadow 放 CPU fp32（6.4GB RAM），每 N 步才同步到 GPU 更新一次**（省 6.4GB 显存）；也可选 GPU bf16 shadow +3.2GB |
| 保存（2026-12-26 最终，A/B 两种磁盘） | 每 500 步或 20 分钟写一份到 `$WORKSPACE/out/.incoming-{step}/`（A=25GB 盘或 B=100GB 盘，就是当前 workspace）→ fsync+replace → **异步上传远端并读回 sha256 校验** → 更新远端 `latest.json` → 才删上一份。**A 配置**本地最多留 1 份 resume（9.65GB，放得下）；**B 配置**本地随便留但关机全清、必靠远端。一份 ~9.7GB（model 3.21 + Muon momentum 3.21 + EMA 3.21 + 小文件）。→ §2.6 / `docs/PERSISTENCE.md` |
| 验证 | 固定 8–16 条中英提示词+固定 seed 出图（人员看）；验证 loss；可选 CLIPScore 等只做参考，不单独当门禁 |

### 4.5 显存怎么压（**AMD W7900D 48GB / 55GB RAM / 磁盘 A=25GB(保留) 或 B=100GB(清空) 二选一**；计算脚本 `tools/memory_budget.py`）

按 30 层、d=1536、mlp=6144、adapter 87M 算得 **可训练 1.604B**（1.4156B 主干 2D + 0.0826B adaln +
0.0870B adapter + 0.0189B time-MLP + 约 0.0004B 的 1D norms / patchify / final 小头）。以下数字是公式估算
（GB=1e9 B），**不是实测**，脚本是 `tools/memory_budget.py`，可传 `--layers/--d/--mlp` 重算：

**1) 参数 + 梯度 + 优化器（激活之外的全部）**

| 方案 | GB | 备注 |
|---|---:|---|
| **Muon(全部 2D, bf16) + AdamW(1D, fp32 m,v) ← 默认** | **9.63** | 2D 只留 1 份 bf16 momentum |
| Muon 只给 core 2D，其余 AdamW fp32 | 10.76 | 保守版 |
| AdamW 全量：bf16 参数/梯度 + fp32 m,v | 19.25 | 基线 |
| AdamW 全量：bf16 参数/梯度 + **bf16 m,v** | 12.84 | 需要接受精度风险 |
| AdamW 全量：bf16 参数 + **fp32 master** + fp32 m,v | 25.67 | 满血 fp32，40GB 放不下激活 |
| Muon(全部 2D, fp32 参数/梯度/momentum) | 19.25 | 稳，但 1024px 单样本接近极限 |

→ 默认方案比 fp32-AdamW 省 **16GB**、比 bf16-AdamW 省 **9.6GB**；比 fp32-Muon 省 9.6GB。
**诚实说明**：省的不是"AdamW 不能 bf16"，而是 Muon 对 2D 只需**一个** bf16 momentum buffer（无二阶矩、无 v），
且允许参数/梯度保持 bf16。若用 bf16 状态的 AdamW，Muon 额外只省 ~3.2GB。

**2) 激活**：gradient checkpointing 开（每个 block 只存输入：30 层 × tokens × 1536 × 2B ≈ 0.38 GB @4096 token），
重算时单 block 瞬态 ~0.06+；再用 flash/mem-efficient SDPA、bf16、micro-batch 1–2。
估算：固定项 9.63+Spark 3.42+VAE 0.25+context 1.0+余量 ≈ 15–16GB + 激活 0.5–2GB → **256px 约 16GB，1024px B=1 约 16–18GB，
B=2 约 17GB**（再加个把 GB 的 VAE 瞬时/碎片也远小于 40GB）。**结论：40GB 卡足够，按 1024px 单样本跑安排。**
（脚本输出里 stored+working 很小，是因为 GEOM 估算把工作集算成了 2.5 倍单 token 投影；实际要加几十%碎片。）

**3) 其它压显存的开关（按优先级，脚本不建模、要靠 probe）**
- **梯度先累积到 ≥64 有效 batch 再 step**（不是因为显存，而是 Muon 的 NS 每个 step 固定 ~59 TFLOPs：
  256px batch 32 时 NS 占 fwd+bwd 算力的 ~75%，batch 128 才降到 ~19%；1024px 时只有 2–5%）。
  可用 `--ns-steps 5` 默认；若直线加速卡，`ns_steps` 3 也可试，但默认不动。
- **EMA 不做 GPU fp32**（会 +6.4GB）：放 CPU fp32，每 100–500 步同步一次 GPU 更新；或在模型 4–16 层训练完后用 bf16 shadow。
- **VAE encode 在单独阶段**：先把整 micro-batch 的图用冻结 VAE 编码（no_grad）→ `.detach()` → 删除原图张量 →
  再进 DiT 前向；1024px 可开 tiling/slicing 控制瞬时激活（+2–4GB 峰值，不会与 DiT 激活叠加）。
- **Spark/VAE 前向全部在 `torch.no_grad()`**，权重 bf16，不建优化器状态；文本 embedding 在线算完即释放。
- **不要** 引入 bitsandbytes 8-bit（ROCm 不可用）、xformers、FlashAttention 第三方包；只在 PyTorch 原生 SDPA 上做。
- 还不够时按序降：micro-batch token → 1024 降到 768 → 再降到可训练宽度（**低于 1.5B 需先告知你**）。
  绝不要把 Muon 换成 fp32 master/LoRA 来"省显存"——那就偏离"从零训 1.5–2B"的目标。
- **55GB RAM**：num_workers≤2、prefetch 2；不要整读 metadata parquet（4.1GB）进内存；只流式。可选 CPU offload
  Muon momentum（3.2GB）到 RAM 换显存，但每步 PCIe 往返会拖慢，非默认。EMA shadow 放 CPU fp32 6.4GB（RAM 55GB 足够）。
- **配置 A：25GB workspace（关机保留）**：代码+环境+Spark/VAE（~12GB）+ **1 份 resume 9.65GB** = 21.6GB（余 3.4）；
  放不下 GGUF 对拍(3.42GB) 与第二份 resume → 写新的前必须先上传校验旧的、再删旧的（或 checkpoint 全不留本地、总从远端拉）。
  checkpoint 永久副本在远端（§2.6）。`--save-total-limit 1`（或全在远端）。
- **配置 B：100GB workspace（关机全清）**：pip/wheel 缓存、GGUF、checkpoint 临时目录（~20GB）、数据流式缓冲 4–8GB、
  VAE debug latents ≤1GB、日志/样例图 2GB —— 约 50–55GB，全可重建；**绝不放唯一一份**。每次开机 `bootstrap.sh` 重建。
  把 `TMPDIR/HF_HOME/TORCH_HOME/PIP_CACHE_DIR` 指到 workspace（B）；A 下要挪开（见 `docs/PERSISTENCE.md` §2.2）。

> 以上都是**估算**：真正的峰值要等 `scripts/probe_env.py` 在目标卡上跑一次 1024px B=1/2 的前向+反向，
> 把实测 `torch.cuda.max_memory_allocated()` 写回 `docs/memory_report.md` 再校准本表。数值若超 40GB，
> 按上面的降级顺序处理。

### 4.6 图生图（I2I）

- **默认 I2I-A：SDEdit**（同一套权重，无新参数）。推理：`VAE encode(source) → z0 → x = (1−t0)z0 + t0ε`
  （t0=strength）→ 从 t0 积分到 0。strength 0.3–0.8、CFG 4–5、30–50 步。ComfyUI 工作流：
  `LoadImage → VAE Encode → YunHuiAnimeSampler(strength) → VAEDecode`。训练时**不需要**成对数据；
  为了让它可靠，对每张图除常规训练外，再做一小段 "高 t 噪声-init 训练"（等价于训练分布已覆盖 t0>0，
  SDEdit 不需要新目标）。验证指标：与源图的结构保持（SSIM/LPIPS 区间）与提示词一致性。
- **可选 I2I-B：带参考图/指令的成对条件模型**（如果你要的是"线稿上色、修图、参考图一致风格"）。
  设计：在 patchify 处多接一路 16 通道的干净参考潜变量（zero-init 的新增投影，初始等价于 I2I-A 的
  能力），条件 dropout 10–20% 让模型兼容无参考；需要成对数据和额外训练阶段。**默认第一阶段不做**，
  等用户确认语义与数据后再排期。

## 5. 分阶段训练计划、算力与验收

单卡规格（2026-12-26 最终）：**AMD Radeon PRO W7900D 48GB（ROCm）单卡训练**；主机 **55GB RAM / 磁盘二选一：A=25GB 保留 或 B=100GB 关机清空**；**最大 1024×1024**（用户确认）。

| 阶段 | 目标 | 数据/分辨率 | 硬件/步数现实（单卡） | 通过标准 |
|---|---|---|---|---|
| S0 冒烟 | 代码正确性 | 玩具：dummy 文本/VAE，tiny DiT（D=256, 2 层） | 本机 CPU，分钟级 | 前向 shape、反向有梯度、过拟合 1 张损失下降；全部单测绿 |
| S1 过拟合 | 目标/训练循环正确 | CC0 数据 32–64 张，256px，bf16/gc | **A100 40G 或 W7900D 真机**，几百〜几千步，小时级；`probe_env.py` 必须先过 | 单图几十步可重建；64 张过拟合接近 0 loss；无 NaN；显存 < 40 GB |
| S2 256px | 预训练第一阶段 | CC0 15k（先）→ 视审计扩到大源 | 单卡，有效 batch **≥64**（梯度累积；Muon 的 NS 开销要摊薄），256px；**每个 epoch 1.5 万图，先跑 1–2 个 epoch 看曲线**；W7900D 先跑 100 步测 tok/s | 固定提示词可辨内容/风格；验证曲线稳定；不 OOM |
| S3 512px | 提升结构/面部 | 多数百万级合法数据 | 单卡，512px/batch 1+累积；预算按"卡·天"计，先 10 万步小规模试跑 | 512px 出图可用，提示词跟随明显变好 |
| S4 **≤1024²** | 最终分辨率，多宽高比桶（**宽高均 ≤1024、面积 ≤1024²**，如 1024×1024、896×1024、768×1024、1024×640…） | 1M+ 图，多 epoch | 单卡 1024px/batch 1+累积；这是**数周至数月**的量级，需另行批准的卡时预算；磁盘只留 rolling resume + best EMA | 1024² 质量/多样性达到内部基线；人工盲评 |
| S5 I2I/调优 | I2I-A 验证；可选 I2I-B、蒸馏 | 同一数据集 + 可选成对集 | 单卡推理/小规模调优 | strength 扫描可用；可选参考条件有效；不进主线则只做 I2I-A |

**算力提示（估算优先于承诺，请按实测 MFU 校准）**：可训练 1.6B，前向+反向约 `6·N·T` FLOP/样本。
按 token 数：256px→256 token、512px→1024 token、1024px→4096 token（patch 2×2，潜变量 8×）。
**A100 40GB BF16 峰值 312 TFLOPS**，按 30% MFU ≈ 9.4×10¹³ FLOP/s → 1024px 约 **2.4 样本/秒**，
**100 万图 1 epoch ≈ 4.9 天**；512px 约 4× 快（1.2 天/100 万）；256px 约 16× 快（**7.3 小时/100 万**，
CC0 15k 约 **6.6 分钟/epoch**）。10 epoch×100 万图 1024px ≈ 2 个月单卡。
**W7900D（RDNA3，48GB，FP16 矩阵 106 TFLOPS、FP32 53 TFLOPS、864 GB/s；BF16 峰值官方未列、是否原生取决于
ROCm 版本，必须实测）**：即便同 MFU 也只有 A100 的 1/3 左右（106/312），1024px 1M 图 1 epoch 预计 15 天
量级（106/312 折算 A100 的 4.9 天 × 3.1）；具体以 `probe_env.py` 的实测 tok/s 为准。
结论：**单卡从零训练到 S4 是多月至以年计的投入**；现实路径是 S0→S1→S2（256px 收敛验证）→按实测吞吐
决定是否继续加卡时。本机只能跑 S0。"从零训练"的数据量×卡时的预算需要你另行确认（见 §9）。

## 6. GGUF 与 safetensors"质量都不能降低"：如何真正做到、如何验证

1. **训练期不用 GGUF**：训练端只用官方 safetensors（BF16，revision 固定），冻结 Spark，**零参数更新**；
   Adapter 单独保存。因此 safetensors 侧的教师信号不被训练破坏。
2. **推理双后端，同一 Adapter**：`spark_backend = safetensors | gguf`，都输出同一接口的形状/attention mask。
   默认推荐 16-bit GGUF（3.42 GB）或 safetensors（3.42 GB）；Q8_0 需过门禁才进入支持列表；
   Q4_K_M 是明显有损的，**不纳入"不降质"承诺**（可用于低配实验）。
3. **硬门禁**（`eval/parity.py`，在 GPU 推理端跑；本地无 GPU 时只做代码单测）：
   - 输入 100+ 条中英/标签混合提示词，同一 tokenizer 产生完全相同 input_ids；
   - 比对每个 token 的 last hidden state（2048 维）：BF16 GGUF vs safetensors 的逐 token 余弦均值 ≥ 0.999、
     5% 分位 ≥ 0.995（初定阈值，按实测校准）；Q8_0 门限另行设定。
   - 对 Adapter 输出做同样的余弦/L2 比较（防止 TE 的微小差异被 adapter 放大）；
   - 端到端：固定 seed/步数/CFG 对 20–50 条提示词出图，看与 safetensors 参考图的 LPIPS/CLIPScore 差异，
     不允许出现系统性质量回退；必要时做盲评。
   - 任一档不达标 → 该档在 registry 标 `blocked`，文档与节点下拉框中都不可选；不写"无损"。
4. 可选"量化鲁棒 Adapter"：若必须支持 Q8_0，可在 Adapter 训练时加入 `h_gguf` 与 `h_safetensors` 的一致性
   项 L_cons（仅训练 Adapter，不动 TE 权重）；这能减小适配误差但不能消除 Spark 本身的量化误差，仍需门禁。
5. 不把 Adapter 权重混进 TE checkpoint，也不对 TE 做 LoRA/微调/再量化。

## 7. 目录结构与软件架构（实现阶段落地）

```
text2img_models/
├─ docs/PLAN.md                     ← 本文件
├─ docs/DATASETS.md, docs/COMFYUI.md（实现时补）
├─ configs/
│  ├─ assets.lock.json              # 固定 HF revision/sha、文件清单；fetch_assets.py 读取
│  ├─ datasets/*.yaml               # 数据注册表（enabled、license、filters、mixing）
│  ├─ stage0_cpu_smoke.yaml
│  ├─ stage1_overfit.yaml … stage4_1024.yaml
│  └─ adapter.yaml
├─ src/yunhui_anime/
│  ├─ models/dit.py                 # YunHuiAnimeDiT、Block、RoPE、AdaLN
│  ├─ models/text_adapter.py        # SparkTextAdapter
│  ├─ models/vae.py                 # Qwen VAE 封装（encode→normalized z，decode←z）
│  ├─ text/spark_hf.py              # HFSparkBackend (safetensors)
│  ├─ text/spark_gguf.py            # GGUFSparkBackend (llama.cpp 逐 token 隐状态)
│  ├─ text/tokenizer.py             # 固定模板、长度/掩码约定
│  ├─ data/registry.py              # 读取 datasets/*.yaml + 许可/分级白名单
│  ├─ data/streaming.py             # HF streaming / ModelScope WebDataset 分片
│  ├─ data/captions.py, filters.py, collate.py
│  ├─ train/trainer.py, flow_loss.py, checkpoint.py, ema.py
│  ├─ pipelines/YunHui_pipeline.py  # T2I / I2I 的 diffusers 封装
│  ├─ export/comfy.py, diffusers_fmt.py
│  └─ eval/parity.py, sample_grid.py, metrics.py
├─ tools/fetch_assets.py            # 只下载 TE/VAE/GGUF 权重，sha+revision 校验
├─ tools/count_params.py, tools/memory_budget.py   # 参数/显存/内存/磁盘预算估算（已写）
├─ tools/count_remote_parquet.py                   # 只读 metadata 统计 rating（已写）
├─ tools/precompute_latents.py（已从计划去掉：25GB 盘放不下）
├─ scripts/train.sh                 # 单卡 python -m yunhui_anime.train（待实现）
├─ scripts/probe_env.py             # 真机第一天：CUDA/ROCm、bf16、SDPA、显存、实测 tok/s
├─ configs/hardware/a100_40g.yaml, w7900d_rocm.yaml
├─ comfy/ComfyUI-YunHui-anime/     # 自定义节点包 + workflows/t2i.json, i2i.json
├─ tests/                           # pytest，CPU 可跑
├─ reference_downloads/             # 已下载的参考源码（非运行时依赖）
└─ docs/PLAN.md
```

计划中的 CLI（**现在是接口设计，代码尚不存在**）：

```powershell
python tools/fetch_assets.py --config configs/assets.lock.json      # 下载并校验 Spark/VAE（约 3.7GB）
python scripts/probe_env.py --config configs/hardware/a100_40g.yaml --tokens 4096   # 真机第一步：显存/吞吐
python -m yunhui_anime.train --config configs/stage3_512.yaml       # 单卡，无 torchrun
python -m yunhui_anime.export.comfy --ckpt out/ckpt-last --out release/YunHui-anime-v0.1.safetensors
python -m yunhui_anime.eval.parity --safetensors ... --gguf ... --prompts eval/parity_prompts.txt
pytest -q
```

（`tools/precompute_latents.py` 从计划中**去掉**：25GB 盘放不下全量潜变量缓存，默认在线 VAE 编码。）

环境（云机实测）：python 3.12.3、**torch 2.12.0+rocm7.14.1**（镜像自带、不占 workspace）、cuda(ROCm) available、
AMD Radeon Pro W7900D、bf16=True、47GB VRAM、HF_ENDPOINT=hf-mirror；**不改 torch/ROCm**。
另核对了 PyTorch v2.10.0 与 v2.12.0 的源码 `torch/optim/_muon.py`：**`torch.optim.Muon` 存在**，签名
`(params, lr, weight_decay, momentum, nesterov, ns_coefficients, eps, ns_steps, adjust_lr_fn)`；
只接受 2D 参数；`adjust_lr_fn` 支持 `original|match_rms_adamw`（**没有** 2.16 才有的 `spectral_unclamped`——
我们默认用 `match_rms_adamw` 不受影响）；`momentum_buffer=zeros_like(p.grad)`；NS 内部 `grad.bfloat16()`。
只需 pip 加装（完整清单见 **`requirements.txt`**，自检 `python tools/check_env.py`）：
`transformers==4.57.1`（Spark 模型卡要求；钉死 **huggingface-hub<1.0、tokenizers 0.22–0.23**，否则 transformers 4.57.1
装不上/带不动）；`diffusers==0.36.0`（已核对含 `AutoencoderKLQwenImage`，0.37+ 未验证）；
`safetensors>=0.4.3`、`datasets>=3.0`、`requests`、`aiohttp`、`fsspec`、`pyarrow`、`einops`、`Pillow`、`pyyaml`、`tqdm`、`psutil`；
可选 `accelerate`、`gguf`、`pytest`；不装 bitsandbytes/xformers/flash-attn/llama-cpp-python。
环境用 `uv.lock`/`requirements.lock` 锁全版本；CPU 本机不安装 CUDA torch，用玩具配置跑单测。
本机（CPU）用 torch 2.16 的 Muon 做函数级验证：仅接受 2D 参数、`momentum_buffer=zeros_like(p.grad)`（grad bf16 → buffer bf16）、
NS 内部转 bf16。云端是 2.12.0（同一 API）——在云机上跑同样的单测；同样需实测 NS 的 bf16 矩阵乘。见 `tools/memory_budget.py`。
**云机 pip 状态（2026-12-26 check_env 输出）**：缺 diffusers/datasets/pyarrow；transformers 5.22.2→4.57.1、
huggingface_hub 2.4.0→0.36.2、tokenizers 0.23.3→0.22.2 要降；**用 `--no-deps` 装，别让 pip 动 torch**。
注意 datasets>=5.1 要求 hub>=1.31，会和 transformers 4.57.1 冲突 → **datasets 钉 5.0.1**（要求 hub<2.0,>=0.25）。

## 8. ComfyUI 交付形态

**必须通过节点包**（目录名 `ComfyUI-YunHui-anime`，复制到 `ComfyUI/custom_nodes/` 安装；不改上游源码）：

- 放置文件：
  - `ComfyUI/models/diffusion_models/YunHui-anime-v0.1.safetensors`（单文件 BF16 DiT，供自定义 Loader；
    文件头 metadata 写入 `yunhui_anime_config`、参数统计、训练步数、训练数据指纹）；
  - `ComfyUI/models/text_encoders/Spark-X2.6-1.7B/`（safetensors 目录，含 `modeling_spark.py` 等）
    或 `Spark-X2.6-1.7B.gguf`；`YunHui-anime-text-adapter-v0.1.safetensors`；
  - `ComfyUI/models/vae/qwen_image_vae.safetensors`（Anima 镜像同名文件或由 Qwen/Qwen-Image 转换，
    两者哈希核对后使用）。
- 节点（名称在设计评审时最终确定）：
  1. `YunHuiAnimeLoader` → `MODEL`（读取单文件并构造本征模型；支持 dtype/offload 选项）；
  2. `YunHuiAnimeSparkEncode` → `CONDITIONING`（输入 text、`backend(safetensors|gguf)`、max_tokens≤128；
     内部用冻结 Spark + Adapter；含 padding mask；空文本作为 CFG 无条件）；
  3. `YunHuiAnimeFlowSampler`（flow matching Euler，steps/CFG/shift/seed；接受可选的初始 latent 与
     `strength` 支持 I2I；输出 latent）——用 ComfyUI 的 VAE 解码、模型补丁系统（ModelPatcher）接入，
     避免 fork 核心；如果实际接口不允许，退路是节点包内实现完整采样并用核心 `VAEDecode`；
  4. 工作流：`workflows/t2i.json`（EmptyLatentImage→FlowSampler→VAEDecode→SaveImage）、
     `workflows/i2i.json`（LoadImage→VAEEncode→FlowSampler(strength)→VAEDecode→SaveImage）。
- **"支持 ComfyUI 加载"的验收**（在目标 GPU 机的 ComfyUI 实测）：
  - 节点出现在 ComfyUI，加载单文件不报错，T2I/I2I 工作流能通过 HTTP API 批量出图；
  - 与 diffusers 参考管线（同权重、同 seed、同 dtype、同 schedule）逐像素/潜变量对拍，误差在容差内；
  - Qwen VAE 的归一化在 ComfyUI 与我们的管线完全一致（相同输入解码结果余弦 ≥ 0.9999）；
  - `backend=gguf` 与 `backend=safetensors` 走同一 workflow，通过 §6 门禁；
  - ComfyUI 版本/commit 记录在 `docs/COMFYUI.md`；节点包只在验证过的版本上宣称支持。
- 另外提供 diffusers 目录布局 + 自定义 Pipeline（可选），以及 `YunHui-anime-v0.1-bf16.safetensors`
  单文件；不承诺、不宣传"上游原生 Anima 路径可直接加载"。

## 9. 必须由你确认的关键决定（影响后续实现和花多少钱）

1. **训练卡与资源（已确认，2026-12-26 最终）**：**只用 AMD Radeon PRO W7900D 48GB（ROCm）单卡**；**55GB RAM**；
   磁盘**二选一**：**A=25GB workspace（关机保留）** 或 **B=100GB workspace（关机全部清除）**（不组合）；支持分辨率**上限 1024×1024**；**优化器 Muon**；
   带宽已实测（4 并发 225.7 MB/s / 1.8Gbps，整库 5.6h）不是瓶颈，**算力约 A100 的 1/3 是瓶颈**。仍待确认：
   - （已确认、云机实测）**官方镜像 torch 2.12.0+rocm7.14.1（不占 workspace）**，cuda(ROCm) avail=True、W7900D、bf16=True、47GB VRAM；
     `torch.optim.Muon` 存在。**但镜像里 transformers 是 5.22.2 / hub 2.4.0 / tokenizers 0.23.3 → 必须按 requirements.txt 降到
     transformers 4.57.1 + hub 0.36.2 + tokenizers 0.22.2**；缺 diffusers/datasets/pyarrow 要装。
     仍待实测的是：ROCm 上 `torch.cuda.is_available()`、`is_bf16_supported()`、SDPA、**Muon NS 的 bf16 矩阵乘**、以及真实步速。
   - 是否接受"先 S1/S2（256px）实测吞吐，再决定 S3/S4 的卡时"？W7900D 单卡从零到 1024px 是数月到年计。
   - 能用多少小时/预算？按 W7900D 的卡时价格给预算才能定 S3 是否启动。
   - **断电清空 + checkpoint 持久化（§2.6 / docs/PERSISTENCE.md）**：远端的持久化目的地用哪个——阿里 OSS / 腾讯 COS /
     S3 / ModelScope 私有数据集？它的上传速度多少？**磁盘用 A（25GB 保留）还是 B（100GB 关机清空）**？
     （推荐 A：省掉每次开机重新装小包/下权重；A 下要确认 `/tmp`、`/root/.cache` 是否计入 25GB 配额。）
   - **Newton-Schulz 开销**：Muon 每 step 约 59 TFLOPs 固定开销 → 需要有效 batch ≥64（256px 建议 ≥128）才能摊薄；
     你的卡时预算是否允许这种 batch？若显存/内存紧张可把 Muon 改为"只给 core 2D 矩阵"（10.76GB）或 fp32（19.25GB）。
2. **"图生图"的语义**：默认 I2I-A = SDEdit（原图+重绘强度，无需配对数据，本方案第一阶段就做）。
   还是你要 I2I-B = 成对数据的指令编辑/线稿上色/参考图一致性（需要额外模块和数据）？请明确。
3. **内容配额（已确认，2026-12-25）**：SFW 15,000,000 张 + NSFW 5,000,000 张，两者都训练
   （SFW=general+sensitive，NSFW=questionable+explicit；四档完整统计见 §3.5）。仍待确认：
   - 只靠 `danbooru2026`+`gelbooru2026` 只有 **SFW 11.0M / NSFW 4.52M**，距目标差 **SFW 3.99M、NSFW 0.48M**。
     补 SFW 缺口用 `deepghs/danbooru2024-sfw`（6.46M，去重后净增待测）可以吗？或你有自己的合法数据？
   - `deepghs/*_full`（sankaku/yande/konachan/gelbooru_full 等）是 gated，**云机上 huggingface.co 不通、hf-mirror 对
     gated 也 403，所以它们现在用不了**（不再问你 token）。当前可用补充源 = 非 gated 的 `deepghs/danbooru2024-sfw`
     + ModelScope `leafmoone/webdataset_danbooru_v3`（各子集重叠/分级不明，需抽检与去重）。是否接受只用这两类？
   - NSFW 是否接受缩到实际 4.52M（不硬凑 5M）？NSFW 的年龄/未成年人过滤是要用独立分类器（需付费/授权）
     还是只用标签规则 + 人工抽检？这个直接决定 NSFW 桶能不能启用。
   - 是否要求可商用？booru 的 MIT 只覆盖元数据，图片版权仍属原作者；默认按研究/非商用处理。
   - 提醒（法律与内容风险，不是推脱）：20M 张 NSFW 动漫图的年龄合规无法靠标签完全保证，需你确认来源与
     使用合法性、以及是否有可用的 CSAM hash 库/分类器资源。
4. **结构选择**：默认采用 DiT + cross-attention（1.5–2B，符合"UNet 角色"）；你是否要求传统卷积 U-Net？
5. **是否接受**"发布时 Q4_K_M 不属于不降质支持列表、Q8_0 需通过门禁"这一表述。

## 10. 实施顺序（方案确认后）

1. P1 脚手架：`pyproject`/lock、`fetch_assets.py`（revision+sha 锁）、模型源码（DiT/Adapter/VAE 封装）、
   `count_params.py`、单元测试（本机 CPU）。
2. P2 文本端验证（GPU）：加载 Spark safetensors，导出最后一层隐状态形状/长度；GGUF 后端对拍脚本；
   VAE encode/decode 对拍（diffusers vs ComfyUI）。
3. P3 数据：registry + CC0 流式加载 + 清洗/collator + 许可白名单 + **SFW/NSFW 分桶与 quota 检查**；
   CC0 15k 用于管线验证，大源（danbooru2026/gelbooru2026/danbooru2024-sfw）按 §3.5 配额与审计启用。
4. P4 训练：S0 玩具 CPU 冒烟 → S1 单图过拟合 → S2 256px 云上小规模；出固定样例与曲线评审。
5. P5 扩展：S3/S4 512→1024 多桶、EMA、断点恢复（单卡无损）、I2I-A 验证；如需要再做 I2I-B。
6. P6 交付：ComfyUI 节点包 + 两个 workflow + 对拍测试 + GGUF 门禁 + 模型卡/数据来源声明。

---

### 参考来源

- Spark-X2.6-1.7B 模型卡与源码：[HF 主仓库](https://huggingface.co/XHToken/Spark-X2.6-1.7B)、
  [Base](https://huggingface.co/XHToken/Spark-X2.6-1.7B-Base)、[GGUF](https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF)。
  本地方案依据：`reference_downloads/modeling_spark.py`、`configuration_spark.py`、`tokenizer_config.json`。
- Qwen-Image VAE 配置：[Qwen/Qwen-Image vae/config.json](https://huggingface.co/Qwen/Qwen-Image/blob/main/vae/config.json)
  （`z_dim=16`、`dim_mult=[1,2,4,4]`、`latents_mean/std` 均在该文件）。
- Anima（2B 动漫文生图，Qwen-Image VAE 的实践参照）：[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)。
- ComfyUI 参考实现：`comfy/model_detection.py`、`comfy/supported_models.py`（Anima 在 ~1170 行）、
  `comfy/ldm/cosmos/predict2.py`、`comfy/latent_formats.py`（Wan21 16 通道）。
- 数据候选：见 §3.1 的链接表格（均为只读元数据核查，未下载数据）；ModelScope 数据：
  [leafmoone/webdataset_danbooru_v3](https://www.modelscope.cn/datasets/leafmoone/webdataset_danbooru_v3)、
  [deepghs/anime_dbrating](https://www.modelscope.cn/datasets/deepghs/anime_dbrating)。
