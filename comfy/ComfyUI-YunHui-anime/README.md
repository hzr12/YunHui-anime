# ComfyUI-YunHui-anime

Custom node pack that loads the **YunHui-anime** DiT into ComfyUI and provides
text-to-image (T2I) and image-to-image (I2I) workflows.  Upstream ComfyUI does not
know this architecture; this pack is self-contained and does not patch ComfyUI core.

## Install

1. Copy (or symlink) this folder into `ComfyUI/custom_nodes/ComfyUI-YunHui-anime`.
2. Place the model files:
   - `ComfyUI/models/diffusion_models/YunHui-anime-v0.1.safetensors`
     (single BF16 file with `dit.*` and `adapter.*` keys; an optional
     `YunHui-anime-v0.1.json` beside it carries the DiT/adapter config)
   - `ComfyUI/models/text_encoders/Spark-X2.6-1.7B/` (safetensors; GGUF backend planned)
   - `ComfyUI/models/vae/qwen_image_vae.safetensors` (use ComfyUI's own VAELoader)
3. Restart ComfyUI.  Nodes appear under the **YunHui-anime** category.

## Nodes

| Node | Inputs → Outputs | Purpose |
|---|---|---|
| `YunHuiAnimeLoader` | model_name, dtype → `MODEL`, `adapter` | loads the DiT + text adapter |
| `YunHuiAnimeSparkEncode` | adapter, text, backend(safetensors\|gguf), max_tokens ≤128 → `conditioning` | frozen Spark encoder + trained adapter; empty text = CFG unconditional |
| `YunHuiAnimeFlowSampler` | model, conditioning, width/height ≤1024, steps, cfg, shift, seed, strength, optional latent → `LATENT` | flow-matching Euler; T2I with `strength=1.0`, I2I with `strength<1.0` + input latent |

Decoding uses ComfyUI's standard `VAEDecode` with the Qwen-Image VAE — the latent
normalization matches training exactly (per-channel mean/std from the VAE config).

## Workflows

- `workflows/t2i.json`: EmptyLatentImage → FlowSampler → VAEDecode → SaveImage
- `workflows/i2i.json`: LoadImage → VAEEncode → FlowSampler(strength) → VAEDecode → SaveImage

## Status

Node implementation is exercised end-to-end with tiny dummy weights (loader →
encode → sampler → T2I and I2I latent shapes).  Real-weight validation, GGUF
backend and pixel-parity against the diffusers reference pipeline are follow-up
work (see docs/PLAN.md §8 acceptance list).
