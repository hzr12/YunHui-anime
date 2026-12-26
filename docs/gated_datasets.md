# Hugging Face gated 数据集清单（2026-12-25 核查）

> 通过 HF API（hf-mirror 镜像）查询 `gated` 字段与文件树得到；**只看了元数据/文件清单，没下载任何内容**。
> `gated=auto`：登录 HF 账号、在数据集页点接受条款即自动通过；`gated=manual`：需要作者人工审批。
> 两种都要 HF token（`hf_...`，只读权限即可）。
> README / 数据文件对 gated 数据集会返回 401/403（本次验证过），**同意条款后才能读**，所以下面的行数/分级
> 分布均未核实（除已注明者）。

## A. deepghs 的 booru 系（全部 `gated=auto`，`license=other`，需读其 LICENSE）

| 数据集 | 图像分片（tar 数量 / 体积） | 备注 |
|---|---|---|
| [deepghs/sankaku_full](https://huggingface.co/datasets/deepghs/sankaku_full) | 500 tar ≈ **12.42 TB**（另有 500 json sidecar） | 体量最大；含 NSFW；size_categories 10M–100M |
| [deepghs/gelbooru_full](https://huggingface.co/datasets/deepghs/gelbooru_full) | 500 tar ≈ **8.56 TB** | 10M–100M；有 tables/ 元数据 |
| [deepghs/zerochan_full](https://huggingface.co/datasets/deepghs/zerochan_full) | 500 tar ≈ **3.26 TB** | 1M–10M；table-1/2.parquet |
| [deepghs/yande_full](https://huggingface.co/datasets/deepghs/yande_full) | 500 tar ≈ **2.47 TB** | 1M–10M |
| [deepghs/e621_newest](https://huggingface.co/datasets/deepghs/e621_newest) | 500 tar ≈ **1.41 TB** | 兽向（e621），非动漫主力，可忽略 |
| [deepghs/anime_pictures_full](https://huggingface.co/datasets/deepghs/anime_pictures_full) | 500 tar ≈ **0.72 TB** | 100K–1M |
| [deepghs/konachan_full](https://huggingface.co/datasets/deepghs/konachan_full) | 500 tar ≈ **0.44 TB** | 100K–1M；壁纸站 |
| [deepghs/danbooru2024](https://huggingface.co/datasets/deepghs/danbooru2024) | 500 tar ≈ **5.27 TB**（另 500 个同名 .json sidecar；images/0000.tar…） | 2024 全量（8.3M 源，含 NSFW）；~10M 档 |

WebP 4Mpixel 变体（同样 `gated=auto`，`license=other`，图转为 WebP，读起来更省）：
`deepghs/danbooru2024-webp-4Mpixel`、`deepghs/gelbooru-webp-4Mpixel`、`deepghs/sankaku-webp-4Mpixel`、
`deepghs/yande-webp-4Mpixel`、`deepghs/konachan-webp-4Mpixel`、`deepghs/zerochan-webp-4Mpixel`。
另有 `KBlueLeaf/danbooru2023-webp-4Mpixel`（`gated=auto`，**MIT**，2023 版约 5M 图）。
非图像：`deepghs/AnimeText`（`auto`，cc-by-nc-sa-4.0，10 万–100 万）和
`deepghs/nsfw_detect`（`auto`，MIT，1 万–10 万，分级/NSFW 检测用）。

注意：**`deepghs/danbooru2024-sfw` 不是 gated（gated=False）**，6.46M 行 metadata 可直读（本次已读过 row group），
可无 token 使用；与 danbooru2026 有重叠，需去重后算净增。

## B. 其它 gated 的图文数据集（可能直接补足 15M+5M）

| 数据集 | gating / 许可 | 规模（文件树实测） | 说明 |
|---|---|---|---|
| [Xuness/Full-Danbooru-Complement](https://huggingface.co/datasets/Xuness/Full-Danbooru-Complement) | auto / other | release-2026-08 的 shards 按分级拆：`rating_g` 16 parquet ≈41 GB、`rating_s` 9 个 ≈24.4 GB、`rating_q` 2 个 ≈4.4 GB、`rating_e` 3 个 ≈7.8 GB | **按 rating 切好**，最贴合 SFW/NSFW 配额；字段/是否含图需同意后看 |
| [BootsofLagrangian/danbooru-202603-webp90-noresize](https://huggingface.co/datasets/BootsofLagrangian/danbooru-202603-webp90-noresize) | auto / 未声明许可 | `images/` 1000 tar ≈ **3.64 TB**；`metadata/train-*.parquet` ≈5.62 GB；含 audit/、release_manifest.json | 2026-03 快照，WebP q90 不缩图，10M–100M 档 |
| [Amber-River/Pixiv-2.6M](https://huggingface.co/datasets/Amber-River/Pixiv-2.6M) | auto / **MIT** | `webp/` 500 tar ≈326 GB；`metadatas.jsonl` ≈24.5 GB；tags 3.4 GB、embeddings 31 GB | 260 万 Pixiv 图，有美学分文件，偏 SFW/插画 |
| [MatchaCuratio/Pixiv-2.6M](https://huggingface.co/datasets/MatchaCuratio/Pixiv-2.6M) | **manual** / other | 283 tar ≈**515.8 GB**；`manifest.jsonl` ≈412 MB | 需作者审批 |
| [MatchaCuratio/Anime-2024Dru768-8M](https://huggingface.co/datasets/MatchaCuratio/Anime-2024Dru768-8M) | **manual** / other | 844 tar ≈**1.55 TB**；`manifest.jsonl` ≈1.19 GB；artist/*.parquet | 名字看是 8M 级、768px 档；需作者审批 |
| [zenless-fab/anime-pictures-wip](https://huggingface.co/datasets/zenless-fab/anime-pictures-wip) | manual / 未声明 | 208 个日期分目录，每目录约 5 GB parquet（总量~1 TB 级） | 2025 年 anime-pictures 增量，可补 SFW |
| [void-lab/curated-booru2026](https://huggingface.co/datasets/void-lab/curated-booru2026) | manual / **Apache-2.0** | 37 个 parquet ≈**37.4 GB** | 100K–1M 档，已筛选，可作去的补充 |
| [MutsumiLab/danbooru_sync_over_9803999_webp](https://huggingface.co/datasets/MutsumiLab/danbooru_sync_over_9803999_webp) | manual / 未声明 | 1000 tar ≈**294.5 GB** | ID>9,803,999 的 danbooru 新图（WebP） |
| [NebulaeWis/gelbooru_images](https://huggingface.co/datasets/NebulaeWis/gelbooru_images) | auto / 未声明 | `images/` 317 zip ≈**1.54 TB**；`gelbooru_metainfo.csv` ≈9.9 GB | gelbooru 图库，可补 NSFW |
| [xi0v/Booru-parquets](https://huggingface.co/datasets/xi0v/Booru-parquets) | manual / **MIT** | 6 个 parquet 共 ≈**11.3 GB**（danbooru 7 GB、gelbooru 2.6 GB、gelbooru_sfw 1.5 GB、konachan 0.15 GB 等） | 数据量小，先当验证集 |
| [Laxhar/pixiv-2.6M-arrow](https://huggingface.co/datasets/Laxhar/pixiv-2.6M-arrow) | auto / **Apache-2.0** | 525 个 arrow ≈表格式数据 | 元数据/文本，不是图（名称直译为 arrow 表） |

被列为 gated 但 **文件树里 `data/` 为空**（只有 audit/manifest 等）：`duongve/dataset_danbooru_new_fork`、
`SumomoLee/danbooru-krea2-2m-metadata`，暂不可用，先别申请。

## C. 对配额的意义（接 docs/PLAN.md §3.5）

- 现状：`danbooru2026`+`gelbooru2026` 非 gated，可直读，实测 **SFW 11.0M / NSFW 4.52M**，差 **SFW 3.99M / NSFW 0.48M**。
- 可先不花申请成本：`deepghs/danbooru2024-sfw`（非 gated，6.46M 行 metadata 可读；`images/` 500 tar ≈ **4.11 TB**
  + 500 个 json sidecar，本次实测文件树）去重后补 SFW；它一家大概率能补上 SFW 的 4M 缺口（去重净增待实测）。
- 若还要更多（或要补 NSFW）：优先申请 `deepghs/*_full`（auto，马上批）里的 `gelbooru_full` /
  `sankaku_full`（量大、NSFW 多）；或 `Xuness/Full-Danbooru-Complement`（auto，**已按 g/s/q/e 拆好**）。
- `MatchaCuratio/*`、`zenless-fab`、`void-lab`、`MutsumiLab` 都是 manual，要等作者批。
- 许可提示：`license=other` 需读 LICENSE 具体条款；`eligible for research` 不代表可商用。booru 类数据集的
  MIT 通常只覆盖元数据/打包，图片版权仍属原作者。NSFW 还须过 PLAN §3.5 的年龄/未成年人过滤。

## D. 批准后要做的第一件事

用 HF token 后，对每个候选只读它的 metadata parquet 的 `rating` / 标签列做与
`tools/count_remote_parquet.py` 相同的全量计数（不下载图片），再按内容哈希与现有两源去重，得到可计入配额的**净增**。
