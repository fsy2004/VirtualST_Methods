# B02 小型开发数据来源可行性审计

日期：2026-09-18。对应 PLAN v0.5 阶段 1 的 H-B02-3。只审计来源元数据；未下载图像、表达矩阵、权重或归档，未安装、训练、运行他人代码或决定最终队列。外部预算实际使用 **3/4 条关键词查询、12/12 次直接读取**；包括失败请求及重复读取，不把失败访问算作已阅读。日志为 `literature/search_b02_data.jsonl`；结构化候选及逐切片大小在 `work/b02_data_candidates.json`。本批未保存外部原始响应缓存，关键事实以链接和工具输出为核验入口；这不是不可变全文快照。

主代理整合：结构化来源记录已保存为`manifests/data_candidates_b02.json`；逐切片患者标签数、三个组件总量、B1与每患者首片总量均通过算术核验。它不核验远端文件内容或生物正确性；精确文件路径与下载后SHA-256仍待获取前后各自确认。

## 当前可支持的判断

HER2ST 的公开材料支持 **8 位患者、36 个切片**的患者分组；36 不是独立患者数。版本化加工数据可公开取得，来源、文件量级及一种小型摄取检查的成本已经具体化。组织块与精确间距仍缺审计，不能据编号创造独立组织块。

相邻候选为 **10x Human Breast Cancer, Block A Section 1，Space Ranger 1.1.0**。它提供另一公开平台来源的可行性入口，但只有 1 名供体，且已被相关公开研究使用。它不能单独支持跨患者泛化，当前也不能称为未见最终确认数据。HER2ST 与它的个人层面非重叠尚未建立；“不同来源页面”不是非重叠证明。

## HER2ST：原始研究、版本与身份

[Andersson 等原论文](https://www.nature.com/articles/s41467-021-26271-2) 为 Nature Communications 12, 6012（2021），DOI `10.1038/s41467-021-26271-2`；相关预印本 `10.1101/2020.07.14.200600` 由 Zenodo 元数据连接。原文 Results 开头及 Fig. 1 描述 8 个 HER2+ 患者 A–H，36 个样本，每个肿瘤取三个相邻或六个等间隔切片。作者把同患者切片视为重复。本批未读完组织收集 Methods/补充图，故确切间距、组织块关系、病例招募来源与全套纳排仍待核对。

[作者仓库](https://github.com/almaan/her2st)、[README](https://raw.githubusercontent.com/almaan/her2st/master/README.md) 与 [Zenodo v3](https://zenodo.org/records/4751624) 形成同一来源的分发路径。Zenodo 描述文件按 `[PATIENT][SECTION]` 命名；GitHub 树有 A1–A6、B1–B6、C1–C6、D1–D6、E1–E3、F1–F3、G1–G3、H1–H3，和 8/36 的原文描述相符。图像原名中的 C1/D2/E1 等标签保留为来源别名，**未把它们解释为已核实组织块**。

| 对象 | 本次确认 | 证据边界 |
|---|---|---|
| 源患者—切片 | A–D 各 6 片；E–H 各 3 片 | 患者内位置顺序/间距和块关系未完成核对 |
| 病理标注 | 作者说明每患者一片有人工作图/标注 | 具体是哪片、盲法和一致性未审计 |
| RNA/细胞组成 | ST 实测计数；另有 clustering 与 stereoscope 输出 | 去卷积来自 RNA 和 scRNA 参考，不是独立测得的真实细胞状态 |
| 版本 | Zenodo v3.0，2021-09-16，DOI `10.5281/zenodo.4751624`；concept DOI `10.5281/zenodo.3957256` | README 仍连旧 record 3957257；该 API 访问失败，未比较内容 |
| 当前作者树 | API 返回 476 entries，truncated=false；git tree SHA `85df7411b987a7dec3feff9718b869a7a82091ec` | 这是 tree SHA，不能冒充已固定的 commit SHA |
| 原始序列入口 | EGA search result 定位 `EGAS00001005577` / `EGAD00001008031` | [EGA study](https://www.ega-archive.org/studies/EGAS00001005577) 仅定位，未打开访问政策，不声称已获原始序列访问权 |

GitHub 树路径分组表明 36 个计数压缩文件、36 个 H&E 图像、36 个 spot-selection 文件。各组总大小如下，是远端声明的文件字节数，不是下载实测值：

| 作者树中的角色 | 文件数 | 声明 bytes |
|---|---:|---:|
| `data/ST-cnts` | 36 | 37,242,079 |
| `data/ST-imgs` 中 H&E | 36 | 339,662,939 |
| `data/ST-spotfiles` | 36 | 502,816 |
| 合计 | 108 | **377,407,834（359.924 MiB）** |

结构化文件保存每患者/切片三个组件的大小及两个实际图像路径示例；完整精确下载路径和内容校验值尚需在获取前从固定树生成。Git blob SHA 不能当作已下载文件的 SHA-256。

[Zenodo API](https://zenodo.org/api/records/4751624) 的归档清单：

| 文件 | 声明 bytes | 远端 MD5 |
|---|---:|---|
| images.zip | 592,058,207 | 383e23ac398790dbdb408ec7b8b5d3b2 |
| meta.zip | 62,598 | 57d358398d7f8cc1410398aa032ff029 |
| count-matrices.zip | 37,242,266 | d0dd522b61892435d21ac437af289ae5 |
| spot-selections.zip | 212,185 | edd47d57c97d9563ca9f3ccc70767c7b |
| code.zip | 996,917,444 | e80da8ecf87e46a9915e295a8ac10330 |

四个数据归档合计 **629,575,256 bytes**，不包括 code.zip；后者元数据称是 2021-05-12 的仓库 clone，当前没有获取必要。images.zip 包含标注材料，不能仅凭来源名称断言与 GitHub H&E 文件逐字相同。解压和处理后占用未知。

Zenodo v3 声明 **open、CC BY 4.0**。归档加密且作者公开解密流程；本记录不保存其口令。本批没有登录、接受新条款或使用任何下载账户。代码的适用许可证未在限定审计中建立；数据许可不能自动覆盖所有代码。EGA 原始序列的正式访问要求待读原站。

## 相邻资源：10x Breast Block A Section 1

[10x 官方 v1.1 页面](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0) 直接可读，发布时间 2020-06-23，Space Ranger 1.1.0。官方描述为 BioIVT Asterand 的 fresh-frozen invasive ductal carcinoma，1 个供体、1 个页面样本；Block A，Section 1，10 µm；slide `V19L29-097` / area `B1`；Nikon Ti2-E H&E，20x/NA 0.75。官方汇总 3,798 spots，median UMI 20,762，median genes 6,026。临床标签 ER+/PR−/HER2+ 为来源描述，不用于推断更多身份。

[Space Ranger 1.0 页面](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-0-0) 仅通过官方域搜索结果定位：2019-12-12、3,813 spots、median UMI 17,531、median genes 5,394。它与 v1.1 的同名标本/slide-area 线索说明需要固定处理版本，而不能把版本数算作患者数。v1.0 数值尚须直接阅读确认后用于正式比较。

官方直接页声明 CC BY 4.0，并明确为供体匿名性不提供 sequence data。因此从该页不能完整重走原始测序到计数流程。页面文本显示 Output and supplemental files / Input files 标签，但本次解析未暴露真实文件名、URL、大小、校验值。矩阵、H&E、坐标、scale factors 是**拟获取的文件类型需求**，不是已核实的远端文件清单。总下载量与解压占用均记 unknown；未测试下载入口或接受条款。

已有本项目 [奠基方法审计](foundations_and_benchmarks.md) 中 ST-Net 和 [2025 基准](https://www.nature.com/articles/s41467-025-56618-y) 使用公开 10x 乳腺材料；基准将其描述为一患者的两片。具体 Section 2 URL 与本页的逐文件 crosswalk 本批未做，后续应按可能同患者保守分组。这也提示它不是新的、未被方法开发使用的独立确认材料。是否被 HEST、STimage-1K4M 或基础模型预训练再次纳入，当前没有样本级证据，不能写成已排除重叠。

## 最小可审查获取方案（尚未执行）

| 选项 | 具体内容与声明载荷 | 能回答的范围 | 先决条件 |
|---|---|---|---|
| HER2ST 单片接口检查 | B1 三组件：657,516 + 4,850,462 + 10,794 = **5,518,772 bytes** | 文件解析、图像坐标与 ID 契约；没有方法有效性/泛化结论 | 固定源版本、精确 URL 和许可适用；记录下载后 hash |
| 每患者一片的开发可行性面板 | A1/B1/C1/D1/E1/F1/G1/H1 三组件，共 **85,909,285 bytes** | 可形成 8 患者的开发输入；是否足够检验特定缺陷尚未设计 | 选择规则先固定且不看表达结果；核清图像尺度、预处理和重叠；不作效能保证 |
| 保留全部患者内切片 | 作者树 108 组件 **377,407,834 bytes**；或 Zenodo 四归档 **629,575,256 bytes** | 若假设需要，保留患者内切片结构 | 不是新增患者；版本/归档对应关系和解压空间待核 |
| 10x 配套文件 | 确定 v1.1，拟需矩阵、图像、位置与尺度；**总量 unknown** | 后续平台/处理敏感性线索；单供体限制保留 | 先只读文件列表/HEAD 等元数据，核大小和条款，再提出具体下载 |

这些是未来可审查选择，**没有替用户选定最终队列，本批元数据预算内未执行数据下载**。下一批先核对来源、用途及授权范围；不把所有普通小文件读取一概设置为额外审批。一供体的 10x 与 HER2ST 比较会同时改变平台、患者和来源；若观察差异，不能直接归因平台。最终假设与公平信息预算决定是否使用这些数据。

## 本机重复、再打包与待补条件

本批只在 `manifests/legacy_freeze.json`、现有文献登记与报告范围查找。旧 manifest 的 28 个记录是冻结方案/原型/结果文件，不能据此建立原始队列存量；未遍历硬盘，**本机是否已有相同原始数据仍 unknown**。旧项目、冻结包均未移动或改写。

GitHub/Zenodo 分发相同研究族，必须同源归组。HER2ST 的下游筛选版本（如使用少于原始 36 片）需逐条解释，不能把缺片自动判成错误，也不能凭不同计数当成独立队列。HEST 与 STimage-1K4M 的具体 accession–patient–section 对照未做；BLEEP 四个连续肝片的独立供体关系也仍未建立，故没有把它当本批独立对照资源。

下一步依赖：补组织收集/补充映射与聚合资源 crosswalk；固定作者树与 Zenodo 版本关系；为拟获取文件生成不可变路径、hash、许可与空间预算；然后在用户选定的缺陷框架下写低成本真实开发实验协议。本批未完成这些条件，不把元数据可行性审计写成科学验证。
