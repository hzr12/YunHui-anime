# ComfyUI-YunHui-anime (native loader)

Only ONE custom node: `YunHuiAnimeLoader` -> outputs official `MODEL` and `CLIP`.
Everything else uses official ComfyUI nodes.

## Install

Copy this folder to `<ComfyUI>/custom_nodes/ComfyUI-YunHui-anime` and restart ComfyUI.
Put your model file in `<ComfyUI>/models/diffusion_models/` (or `<ComfyUI>/models/`):
- `YunHui-anime-v0.1-Q4_K_M.gguf` (GGUF, 901 MB, Q4_K_M)
- or `YunHui-anime-v0.1.safetensors` + `YunHui-anime-v0.1.json`

Spark text encoder (frozen) — choose in the `spark_backend` widget:
- `gguf` (recommended): put `Spark-X2.6-1.7B-Q4_K_M.gguf` (from
  `XHToken/Spark-X2.6-1.7B-GGUF`, ~1.0 GB) in `<ComfyUI>/models/text_encoders/` (also accepts
  `clip/` or `spark/`).  If `tokenizer.json` from `XHToken/Spark-X2.6-1.7B`
  is placed alongside, the exact HF tokenizer is used; otherwise the GGUF's built-in
  gpt2 BPE merges/tokens drive a compatible fallback tokenizer.
- `hf_safetensors`: put the 3.43 GB HF snapshot (`config.json`, `modeling_spark.py`,
  `tokenizer.json`, `model-*.safetensors`) in `<ComfyUI>/models/text_encoders/` or set
  `YUNHUI_ASSETS` to its parent directory.

For VAE decoding, load Qwen-Image VAE (`vae/config.json` +
`vae/diffusion_pytorch_model.safetensors`) with ComfyUI's `VAELoader`.

## Workflow (`workflows/t2i_official.json`)

```
YunHuiAnimeLoader -> CLIPTextEncode (positive / negative, empty string = CFG uncond)
                  -> MODEL ----------> KSampler (euler, cfg 4, steps 30)
EmptySD3LatentImage (official 16-ch latent, H/8 x W/8) -> KSampler
KSampler -> VAEDecode (Qwen-Image VAE) -> SaveImage
```

`_YHModelSampling` implements the exact training flow schedule:
`t' = shift*u/(1+(shift-1)u)` (default shift 3.0) and `x_t = (1-t)z0 + t*eps`,
`v = eps - z0`, so official KSampler / schedulers / CFG work out of the box.
