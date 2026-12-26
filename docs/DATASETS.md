# 数据集需求与申请清单（YunHui-anime）

> 更新：2026-12-26。状态字段是本机通过 HF API（`/api/datasets/{repo}` 的 `gated` 字段）实测的结果。

## 一、当前已可用（无需申请，gated=False）

| 数据集 | 规模 | 用途 | 状态 |
|---|---|---|---|
| [nyanko-devs/danbooru2026](https://huggingface.co/datasets/nyanko-devs/danbooru2026) | 11,740,666 行（SFW 9.36M / NSFW 2.38M） | 主训练池（1000 个 tar，WebP，≤4MP 已解码） | ✅ 直接可用 |
| [nyanko-devs/gelbooru2026](https://huggingface.co/datasets/nyanko-devs/gelbooru2026) | 3,784,478 行（SFW 1.64M / NSFW 2.14M） | 补充池（已与 danbooru2026 内容去重） | ✅ 直接可用 |
| [deepghs/danbooru2024-sfw](https://huggingface.co/datasets/deepghs/danbooru2024-sfw) | 6,457,843 行（全 SFW） | SFW 扩充（与 2026 有重叠，需按内容哈希去重后计净增量） | ✅ 直接可用（metadata + images tar） |
| [alfredplpl/anime-with-caption-cc0](https://huggingface.co/datasets/alfredplpl/anime-with-caption-cc0) | ~15k（CC0） | 全链路管线验证小集 | ✅ 直接可用 |
| [KBlueLeaf/danbooru-8M-qwen3.5-caption](https://huggingface.co/datasets/KBlueLeaf/danbooru-8M-qwen3.5-caption) | 8M 说明（Apache-2.0，10.4GB 说明库） | 只补 caption 文本，不补图 | ✅ 直接可用 |

**结论：首期目标（NSFW 2.5M + SFW 3.0M）只靠 danbooru2026 + gelbooru2026 就够，不需要申请任何 gated 数据集。**

## 二、需要申请的 gated 数据集（为 15M+5M 扩容目标）

以下 6 个都是 `gated=auto`——登录 HF 账号 → 打开数据集页 → 点同意条款即自动通过（无需人工审核）。

| 优先级 | 数据集 | likes | 为什么申请 |
|---|---|---|---|
| ⭐⭐⭐ | [deepghs/gelbooru_full](https://huggingface.co/datasets/deepghs/gelbooru_full) | 74 | 全量 gelbooru，补 SFW/NSFW 两桶，量大 |
| ⭐⭐⭐ | [deepghs/sankaku_full](https://huggingface.co/datasets/deepghs/sankaku_full) | 125 | 规模最大的补充源（含大量 NSFW） |
| ⭐⭐ | [deepghs/yande_full](https://huggingface.co/datasets/deepghs/yande_full) | 30 | 补 SFW 高分辨率图 |
| ⭐⭐ | [deepghs/konachan_full](https://huggingface.co/datasets/deepghs/konachan_full) | 16 | 补 SFW 壁纸级高分辨率 |
| ⭐ | [deepghs/anime_pictures_full](https://huggingface.co/datasets/deepghs/anime_pictures_full) | 13 | 补充源 |
| ⭐ | [deepghs/zerochan_full](https://huggingface.co/datasets/deepghs/zerochan_full) | 11 | 补充源（角色向） |

### 申请操作步骤

1. 注册/登录 huggingface.co 账号（申请必须在与 HF 直连的机器/浏览器上做，云机访问不了 huggingface.co）。
2. 逐个打开上面 6 个数据集页面，顶部会有 "You need to agree to share your contact information to access this dataset"。
3. 点 **Agree and access repository**（`gated=auto` 会立即放行，不用等审核）。
4. 生成一个 **fine-grained token**（Settings → Access Tokens）：勾选 `read` 权限即可；如果之后要用同一 token 上传模型，再加 `write`。
5. 把 token 交给训练机使用：`export HF_TOKEN=hf_xxx`（我们代码里 `HubStore` / 数据加载都会读这个环境变量）。

### ⚠️ gated + hf-mirror 的已知限制

云机只能访问 `hf-mirror.com`（huggingface.co 直连不通）。**镜像对 gated 数据集的文件请求可能返回 403 `GatedRepo`**（之前匿名实测如此；带 token 是否放行**待验证**——镜像通常会转发 Authorization 头，但不保证）。

如果云机上带 token 仍 403，备用方案（已在 [PERSISTENCE.md](PERSISTENCE.md) 覆盖）：
- 在你自己的电脑（能直连 HF）上用 `huggingface-cli download` 拉取 → 转存到我们自己的**非 gated** 私有数据集仓库 → 云机从镜像拉私有仓库（私有+非gated 走镜像可用）。

## 三、训练桶怎么用这些数据

| 桶 | 首期 5.5M | 扩容 20M |
|---|---|---|
| SFW | danbooru2026(g/s) + gelbooru2026(g/s) | + danbooru2024-sfw（去重）+ yande/konachan(g/s) |
| NSFW | danbooru2026(q/e) + gelbooru2026(q/e) | + gelbooru_full(q/e) + sankaku_full(q/e) |

唯一全局排除项：涉及未成年人的性化内容（标签过滤，见 `src/yunhui_anime/data/registry.py` 的 `MINOR_TAG_BLOCKLIST`）。NSFW 桶不做质量/美学过滤。

## 四、验证方式

申请通过后，在**本地**（能直连 HF 的机器）跑一次即可确认：

```bash
export HF_TOKEN=hf_xxx
python -c "from huggingface_hub import HfApi; print(HfApi(token='$HF_TOKEN').whoami()['name'])"
# 然后试拉一个 gated 仓库的小文件：
huggingface-cli download deepghs/gelbooru_full bad_ids.json --repo-type dataset
```
