# Nature Methods 要求与相关论文证据审计 v0.1

> 当前方法候选与证据检查见 [方法规范](../protocols/method_spec_v0.2.md)。下文首版状态保留；用户已在D016选N1/N3。B06为方法/行为层准备，仍无期刊达标结论。

检索/访问日：2026-09-18（Asia/Shanghai）。状态：initial/open；服务 PLAN 阶段 1 的任务边界、证据标准与可复现要求。没有“达标总分”、录用预测或本项目有效性结论。

## 1. 官方要求 → 本项目可执行检查

“O”指官方要求/定位；“P”指本项目将其落实的具体操作，不能把 P 描述成期刊逐字规定。当前尚无选定方法或真实数据结果，下面的研究检查项均未完成。

| 维度 | 官方来源与原文位置 | O：要求/定位（意译） | P：本项目具体检查 | 当前缺口 |
|---|---|---|---|---|
| 实质方法贡献 | [Aims & Scope](https://www.nature.com/nmeth/submission-guidelines/about/aims)，前 3 段 | 新方法或对现有技术的重要改进；具有实际研究价值 | 写出失败—假设冲突—机制修改—可反驳预测；与最强竞争法及简单替代解释分开比较 | 统一文献审计尚开放，无核心贡献 |
| 重要用途 | 同页第 3 段 | 强验证、重要生物问题的应用、与可用方法比较 | 指定一种预测改变研究决策的用途；说明预测误差如何影响该用途 | 用途与外部参照待定 |
| 广泛适用与复现 | [Content Types](https://www.nature.com/nmeth/content)，Article 首段 | 完整技术描述，验证性能、复现、适用性和发现新生物学的潜力 | 任务/信息预算匹配的公平比较；独立来源、失败情境和运行成本；记录可迁移与不可迁移范围 | 数据独立性、真实头对头、机制反证未执行 |
| 统计单位 | [Reporting Summary flat PDF](https://www.nature.com/documents/nr-reporting-summary-flat.pdf)，p.1 Statistics | 报告精确 n 与单位、重复测量、检验、协变量、假设/校正、效应和不确定性；复杂设计说明检验层级 | accession→患者→块→切片→spot 先去重；主分析以相应独立单位推断；种子先汇总 | 未选数据，映射及推断方案待定 |
| 完整设计披露 | 同 PDF，p.2 Life sciences study design | 披露样本量依据、排除、重复、随机化、盲法，即使未采用亦说明 | 预先设排除/停止规则；全候选、失败运行及偏离账本；适用时盲法病理审查 | 仅有框架，尚无实验设计 |
| 报告表 | [Reporting standards](https://www.nature.com/nature-portfolio/editorial-policies/reporting-standards)，Reporting requirements | 生命科学原始研究需报告表；录用后随文发表 | 稿件中逐项对应实际配置和结果，不能用“按计划执行”代替核验 | 最终报告表待真实研究后填写 |
| 数据可得性 | 同页 Availability of data | 原始研究需数据声明，说明验证结论所需最小数据及限制；适用数据类型须存社区库 | 来源、版本、许可、ID、哈希与访问办法；必要小结果可复现；受限资料登记合规获取路径 | 数据权利、可再分发范围与冻结版本未知 |
| 代码与算法 | 同页 Availability and peer review of computer code and algorithm | 核心自定义代码供审稿；需 Code availability；建议可复跑发布与 DOI 归档，鼓励开放许可 | 固定环境、命令、配置、种子、测试与图表重建；发布前审计依赖许可；私有 Git 不等于最终公开复现 | 无最终代码/环境/独立复跑；公开发布需另授权 |
| 技术细节 | [Preparing your material](https://www.nature.com/nmeth/submission-guidelines/preparing-your-submission)，Manuscript file / Methods & Protocols | 方法足以由专家解释和重复 | 写清估计对象、训练与部署输入、拟合边界、数据排除和成本；每条主张追溯输出 | 方法与结果尚未形成 |
| 人体数据披露 | Reporting Summary PDF p.2 Research involving human participants | 报告人群特征、招募与伦理等适用信息 | 逐来源审查合法使用、伦理/豁免与去标识要求；不伪造未知患者身份 | 具体数据未定 |
| 稿件类型与格式 | Content Types，Article；Preparing your material | Article 当前摘要≤150词，正文通常3,000词（编辑可允至5,000），主图表≤6；需稿件和 cover letter | 以核心问题组织主文；格式在写作与投稿前重查，不能反向压缩证据 | 无稿件；格式不是当前研究验收门槛 |
| AI 使用 | Preparing your material，Manuscript file 第1项 | LLM 不符合作者资格；使用应适当记录 | 维护 AI 参与环节与人工核验记录；投稿前复核细化 AI policy | AI 专页本次访问失败；不把该缺口视为允许隐瞒 |

[Submission Guidelines](https://www.nature.com/nmeth/submission-guidelines) 是流程入口。独立最终确认、训练独占预处理、嵌套验证、预训练污染台账和容量/标签预算配平，是本项目针对任务风险设置的质量约束；本轮所读官方页面没有规定统一最小患者数、固定队列数、PCC 门槛、原创定理或任意加权总分。该表也不把 Registered Reports 的两阶段要求套到普通 Article 上。官方鼓励预注册；本项目内部冻结并不自动等于已获期刊 Stage 1 接收。

## 2. 直接相关方法实例及可支持的范围

以下是有意选取的审计实例，不是 Nature Methods 全部相关论文清单。详细字段见主代理整合的文献注册表；此处只保存最影响设计的边界。

| 研究 | 阅读与定位 | 原文证据锚点 | 审计结论（D1，非独立复现） |
|---|---|---|---|
| GHIST，Nature Methods 2025 | 正文/Methods 局部深读；单细胞预测，另有 spot 适配 | [原文](https://www.nature.com/articles/s41592-025-02795-z)，Practical implementation / Application to TCGA-BRCA / Fig.3；[官方代码](https://github.com/SydneyBioX/GHIST) | Xenium 默认按单张图像横向区域分五折；HER2ST 按患者分四折，两者证据单位不同。H&E 是新样本观测输入；固定参考 R 可参与推理，TCGA 另用疾病知识规则。原文全基因 spot PCC 0.16 是该评估结果，不能等同细胞级或跨队列效应。 |
| iSCALE，Nature Methods 2025 | 正文/Methods 局部深读；多捕获融合、配准、扩展与超分辨率，另做 out-of-sample | [原文](https://www.nature.com/articles/s41592-025-02770-8)，Fig.4、Fig.6、Methods tissue specimens、Discussion；[官方代码](https://github.com/amesch441/iSCALE) | 目标样本 daughter ST 参与的重建与仅 H&E 的新样本预测须分层。胃组织含两位患者；两份 MS 样本来自同一患者。病理/IHC 支持部分结构与标志物；不能推成独立患者全转录组真值。作者将 out-of-sample 证据定为初步。 |
| iStar，Nature Biotechnology 2024 | 期刊摘要/元数据与官方 README；正文未完成审计 | [原文](https://www.nature.com/articles/s41587-023-02019-9)，Abstract / Data availability；[官方代码](https://github.com/daviddaiweizhang/istar) | 期刊应校正为 Nature Biotechnology。基础任务是 ST+图像的超分辨率；摘要也描述仅图像切片预测。README 的标准输入含计数与坐标；应逐情境审计，不能一概归 H&E-only 或一概排除。 |
| LazySlide，Nature Methods 2026 | 摘要、Main 与 Benchmarking 局部读；邻近软件/互操作工具 | [原文](https://www.nature.com/articles/s41592-026-03044-7)，Published 20 March 2026 / Benchmarking | WSI 分析与组学互操作，不能作为新 spot 表达预测算法计数；说明有用的软件贡献须按其实际任务验证，不能替代本项目的核心方法学要求。 |

关键边界：
- GHIST 的参考/分割生成细胞表达和 scClassify 生成细胞类型均带估计误差；单细胞标签并非无误的生物真值。原文有低表达/非 SVG 低相关和面板限制；这些是作者结果/讨论，不是本项目重现。
- iSCALE 的 MS跨样本不能计为跨患者确认；相邻切片 IHC 还含配准/取材差异。拟研究的独立性问题应以来源映射核查，不能以百万 superpixels 替代患者。
- 代码公开不等于运行成功。GHIST 与 iStar 仓库显示 GPL-3.0；[iSCALE LICENSE](https://github.com/amesch441/iSCALE/blob/main/LICENSE.txt) 是 Penn 非营利研究许可，不能仅因 GitHub 可访问便标为通用开源许可。本项目未安装、下载权重或复现其结果。

## 3. 版本、2026 补查与未完成项

GHIST [bioRxiv v1](https://www.biorxiv.org/content/10.1101/2024.07.02.601790v1)（2024-07-04）与 2025 正式版按同一研究族连接；中间版本和关键结果变化尚未审计。iStar/iSCALE 预印本谱系本轮未确认。

2026 的 Nature Methods 定向查询目前找到相邻的 LazySlide；不能据此声称该刊 2026 没有其他直接方法。版本追踪同时发现下列预印本，已交主代理/2026 检索代理核实，不在本文件据搜索结果抽取性能：
- [GHIST+：Generalisable tissue-wide molecular reconstruction from histology](https://www.biorxiv.org/content/10.64898/2026.06.09.731252v1.full)。
- [Morpho-FM](https://www.biorxiv.org/content/10.64898/2026.06.15.732498v1.full)。
- [TissueFormer](https://www.biorxiv.org/content/10.64898/2026.07.31.741265v1.full)。

GHIST+ 是后续命名方法的发现线索，尚不能当作 GHIST 正式论文的简单新版本合并。主要缺漏：代表论文补充材料/peer-review files、全部患者映射、预训练数据重叠、训练边界和最新仓库 commit 尚未全面审计；iStar 正文被订阅预览及 PMC 验证页限制。本次 Nature 网页部分首次访问失败，重试带非凭据的 cookie 错误提示参数后取得正文；日志保留失败与成功。下轮先补这些资料，再把可复核失败写入候选缺陷链；本轮不选择主线。


B03补记：SpatialEx（10.1038/s41592-025-02926-6）原站在线日期为2025-12-17，2026卷期；仅取得摘要/参考表/数据可得性预览，Methods不可访问，见b03_citations.md。不把本例计为完成方法深审或“2026首次公开”。官方作者要求在同日首版已读取，本批未重读或声称要求改变。

B04（2026-09-19）：用户已选N1/N3，当前为首轮理论迁移及最小规范准备。本批重新定位官方aims，搜索索引可见，直接访问因IDP跳转失败；其余作者要求未重读，以上官方检查表的核验日仍为2026-09-18。没有证据可宣布要求已满足。N1的实质贡献须超出已有context/domain/centered目标；N3须证明在匹配风险、信息及空间分辨率下有用途收益，不能靠区域变粗/拒绝更多满足表面指标。依据B04竞品审查与D017，此处是本项目落实检查，不是期刊新增规则。

B06（2026-09-19）：成功重读Content Types的Article/Registered Reports与Reporting standards的报告、数据、代码条款；两aims路径和Preparing submission页未取得正文，见search_b06_root.jsonl R01/R02/R06。检查落实为method_spec_v0.2第6节的具体主张/实验/图表/缺口。新机制可运行及已有条件命题不等于重要问题或实质方法贡献；仍需R0–R4的真实患者、强对照、独立确认与复现证据。

B08（2026-09-19）：Aims与Content Types正文取得并局部重读（search_b08_root R11/R14，初次失败也保留）。官方明确包括已有技术的重大改进，并强调实际研究价值、重要生物问题、强验证与可用方法比较；不要求每个公式原创或选择一个无人做过的窄任务。D025落实为完整表达图/空间研究用途的实质改进、方法机制和公平强对照，详见innovation_program_v0.3。TISSUE补入直接Nature Methods近邻，正式2024版题录已核、所读正文为2023更新预印本；其补全输入含目标已测RNA与scRNA参考，但不因任务不同忽略其下游UQ思想。当前仍没有任何“期刊要求已满足”的整体声明。
