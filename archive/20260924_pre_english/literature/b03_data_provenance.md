# B03：HER2ST 固定源版本、再发布映射与单片摄取入口

日期：2026-09-18。服务于 H-B03-3；本文件只报告来源元数据及静态数据契约。实际使用 4 条关键词查询、12 次直接读取，均有响应；原始表达/图像/坐标组件由本子任务下载 **0** 个。主代理若进行 B1 摄取，另记下载和内容核验结果。未运行第三方代码或旧 A1–A3 实现。

## 纠正 B02 的对象类型

B02 把 `85df7411b987a7dec3feff9718b869a7a82091ec` 写成 Git tree SHA；本批 [commits/master 响应](https://api.github.com/repos/almaan/her2st/commits/master) 显示它是 **commit**，日期为 2022-11-27，其 `commit.tree.sha` 为 `a7d6df2e392afde7357f2f9697b2748e95a3fb33`。对[后者固定树](https://api.github.com/repos/almaan/her2st/git/trees/a7d6df2e392afde7357f2f9697b2748e95a3fb33?recursive=1)的直接读取返回相同 tree SHA。两种字段均已核验，不按 URL 字面推断对象类型。历史 B02 不覆盖，B03 manifest 为纠正后的入口。

`manifests/data_candidates_b03.json` 保存该 commit 下 108 个组件的完整路径、声明字节数、Git blob ID，以及 36 切片与 HEST 的逐条 crosswalk。Git blob ID 使用 Git 对象算法，不能冒充文件 SHA-256。实际下载后应同时检查声明 bytes、`SHA1(b"blob "+str(n)+b"\0"+payload)` 及文件 SHA-256。

## B1：可供主代理核查的具体入口

三组件合计 **5,518,772 bytes**；均是原作者公开仓库中的固定 commit 文件。单片仅用于开发材料的数据契约检查，不能提供患者泛化、方法有效性或缺陷大小的证据。

| 角色 | 固定路径 | bytes | Git blob ID |
|---|---|---:|---|
| counts | [data/ST-cnts/B1.tsv.gz](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-cnts/B1.tsv.gz) | 657,516 | `3334df264f77ecb89c3111f49d37336753462ee7` |
| H&E | [data/ST-imgs/B/B1/BT10737_C1_HE.jpg](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-imgs/B/B1/BT10737_C1_HE.jpg) | 4,850,462 | `2f88e1cdbf5fc2ddc79a21e0d61353b659a6915c` |
| selected spots | [data/ST-spotfiles/B1_selection.tsv](https://raw.githubusercontent.com/almaan/her2st/85df7411b987a7dec3feff9718b869a7a82091ec/data/ST-spotfiles/B1_selection.tsv) | 10,794 | `355370440f6b328172f08f57266244f3fa7c902c` |

建议存储于被 Git 忽略的 `work/data/HER2ST/<commit>/B1`；不能把图像原名的 `C1` 自动解释为独立组织块。图像/计数/坐标同组依赖来源路径及元数据，而不是相近文件大小。

### 可访问性与许可分别判断

[固定 README](https://github.com/almaan/her2st/blob/85df7411b987a7dec3feff9718b869a7a82091ec/README.md#L8) L8 说明仓库提供该研究的 data/results/code；L25–28 明确 counts 和 H&E 对应 36 个切片，spot-selection 表用于从原始计数中取组织内 spots。已读公开入口没有要求新的账户、费用或点击同意条款。主代理依据本任务已有授权，可把这些小文件用于本地读取/契约审计；这不构成再分发许可判断。

固定 tree 未发现 LICENSE，README 未明示 GitHub 各数据组件的独立再分发许可证。[旧 Zenodo record 3957257 API](https://zenodo.org/api/records/3957257) 本次成功读取，version 1.0、2020-07-23、CC BY 4.0；B02 已读 v3/4751624 同样声明 CC BY 4.0。这些是对应 Zenodo 记录的许可，尚未证明 GitHub 与归档逐字相同，故不自动赋给 GitHub 文件。代码许可与数据许可必须分开；HisToGene 仓库搜索 API 标识 MIT，但 LICENSE 内容未读，也未复制/执行其代码。即使另有原文声明 GPL，也只能按声明对象解释，不能自动推广为所有数据的许可证。

公开 README 包含作者公开的归档口令；本项目不记录其值。缓存已脱敏，日志分别保存原响应 SHA-256 与脱敏缓存 SHA-256；因此该 README 缓存不能称为逐字原始快照。

## HER2ST ↔ HEST：同源样本已获得逐片对应

[HEST metadata 的固定 Git blob](https://api.github.com/repos/mahmoodlab/HEST/git/blobs/c4348a7787c030e403bebd73639892305b61970d) 对应 `assets/HEST_v1_1_0.csv`，532,046 bytes。本批读取全部 metadata，按完整来源标题/Zenodo ID 匹配 **36 条**，每条都有同一 PubMed 34650042、Zenodo 4751624、patient 与 subseries。仅搜索字符串 HER2 会命中其他乳腺病例；36 的统计使用确切来源过滤，未混入 HER2-negative 或其他研究。

| 源患者 | 原切片 → HEST ID（依次对应） |
|---|---|
| A | A1–A6 → SPA154, SPA153, SPA152, SPA151, SPA150, SPA149 |
| B | B1–B6 → SPA148, SPA147, SPA146, SPA145, SPA144, SPA143 |
| C | C1–C6 → SPA142, SPA141, SPA140, SPA139, SPA138, SPA137 |
| D | D1–D6 → SPA136, SPA135, SPA134, SPA133, SPA132, SPA131 |
| E | E1–E3 → SPA130, SPA129, SPA128 |
| F | F1–F3 → SPA127, SPA126, SPA125 |
| G | G1–G3 → SPA124, SPA123, SPA122 |
| H | H1–H3 → SPA121, SPA120, SPA119 |

这提供来源去重证据：HER2ST、其 Zenodo 分发和 HEST 这 36 条必须归为相同的 8 位源患者，不能包装成两套独立队列。它不证明加工后文件逐字相同，也不证明任一病理编码器预训练实际用过这些数据。相关模型需再核其训练清单。

HEST 对 SPA148/B1 记录 295 tissue spots、9260×9912 图像、estimated pixel size 约 0.6937 µm、spot diameter 100 µm/inter-spot distance 200 µm；这些是 **HEST 加工 metadata**，可作为后续一致性检查线索，不能先当作本项目已测得的原文件内容。精确组织块和源切片间距仍 unknown。

## STP-Bench 与 HisToGene：分别核对，保留反证

### STP-Bench 当前 HEST/BRCA 配置没有这些 HER2ST IDs

[固定 `input/hest/BRCA/ids.csv`](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/input/hest/BRCA/ids.csv) 只有 `TENX99, TENX95, NCBI783, NCBI785`，与 HER2ST 的 SPA119–154 交集为零。这是对“STP 的 HEST/BRCA 必定复用了 HER2ST”的具体反证。核查范围仅是这一配置文件；不能推广为整个 STP 训练/预训练资源无重叠，也不将这四个 ID 自动当成四位已核实独立患者。

### HisToGene 明确指向同源，但实际论文输入目录仍未知

作者 [README 的固定 blob](https://api.github.com/repos/maxpmx/HisToGene/git/blobs/3a341e073bf7c7b1691899e57cfa1793472b5a71) References 指向 `almaan/her2st`；[dataset.py 固定 blob](https://api.github.com/repos/maxpmx/HisToGene/git/blobs/e22ee43ebfeaa63922db9c8d90dc2c1f6ec7cd3b) 的 HER2ST 与 ViT_HER2ST 使用相同 `ST-cnts/ST-imgs/ST-spotfiles` 来源结构。读取深度仅这两个文件，不是独立复现或论文完整代码审计。

| 路径 | 原文位置 | 可支持内容与边界 |
|---|---|---|
| 切片选择 | L84–92、238–248 | `os.listdir` 排序，截取文件名前两字符，取 `names[1:33]`；一个切片 test，其余 train。该逻辑按切片而非患者留出。实际输入目录及论文运行版本未确定，故不量化实际偏差 |
| 32 片的条件映射 | 同上，结合固定作者 36 文件 | **仅当目录恰为原 36 个 counts 文件且无附加项**：选择 A2–G3，排 A1 与 H1–H3，剩 7 患者/32 片。它是条件推演，不是已经证实的论文实际样本表；不能据摘要“32 片”反推此目录条件成立 |
| 计数读取 | L166–169、368–372 | `.tsv`、tab、首列作为 index；该作者 loader 假设先解压。项目摄取器可直接读 gzip，但应保留源文件 |
| spot ID | L171–185、374–388 | 从 `x,y` 经 `np.around` 取整，再用字母 `x` 连接。不是像素坐标 ID；必须额外检查四舍五入碰撞 |
| join | L207–213、410–415 | `cnt.join(pos.set_index('id'))` 默认 **left join**；不是 inner join。计数行缺坐标时可能产生缺失，不能默默删除 |
| pixel 坐标 | L113、268 | 原实现将 `pixel_x,pixel_y` 向下取整用于 patch 中心；审计应保留原浮点数和用于采样的整数值 |
| gene panel | L82、236 | 从预制 `her_hvg_cut_1000.npy` 读取。文件生成与拟合边界本批未读，不认定已泄漏，也不能认定训练独占 |

这个静态例子支持实验协议明确区分切片留出和患者留出的估计对象。要判断其真实后果，需要预先定义的同表示/同面板预算真实开发比较；当前没有该科学结果。

## 本机重复定位与下一步边界

本次只查文件名、大小和修改时间：Desktop 相对目录深度 ≤3；旧项目深度 ≤6；排除 `.git/node_modules/venv/renv/cache` 等和符号链接。实际扫描 258 目录、5,990 文件名，327 个更深目录被裁剪。未找到三个 B1 原始组件同名文件或可识别 HER2ST 原始队列目录；命中的其他名称为审计缓存和无关文档，未读取其内容。这个有界结果不能证明全盘没有重命名、压缩或更深层副本。旧冻结文件和详细实现未改动或读取。

本批元数据算术核验：108 组件、36 切片、8 源患者；全部组件合计 377,407,834 bytes；B1 合计 5,518,772 bytes；36 条 HEST subseries 完整一一对应；STP 配置 ID 交集为零。上述检查不验证图像配准或生物真实性。

主代理的 B1 摄取应预先限定：校验源 bytes/blob/SHA-256；读 counts shape 与唯一 ID；记录 spot-selection 列及 key collision/missingness；检查像素范围；保留所有原始行并单列组织内规则；不把 HEST 加工尺寸差异直接当错误。仅坐标在图内不能证明配准正确。STimage-1K4M crosswalk、原组织收集/块/间距、加工变换和特定编码器预训练重叠本批未闭合。

日志：`literature/search_b03_data.jsonl`；具体来源与不可变路径：`manifests/data_candidates_b03.json`；缓存：`work/b03_data/`。达到本批 4+12 网络预算后停止外部读取，没有追加下载、训练或重新启用旧候选。
