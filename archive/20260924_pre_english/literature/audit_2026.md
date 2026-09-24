# 2026 方法检索与局部原文审计（初版，开放）

检索/阅读日：2026-09-18（Asia/Shanghai）。本文件服务 PLAN 阶段 1 的 S1（任务分层）与 S2（缺陷证据分级）；不推荐最终主线，不重新启动 A1–A3。负责人：methods_2026 子代理；只负责本文件、search_2026.jsonl、work/studies_2026.json。

## 完成范围与证据边界

- 执行 18 个定向查询，分 5 个合并返回批次；另登记 27 个原站 URL 访问、1 次 Europe PMC 空显示探测、1 次既有 API 结果的本地读取。日志共 47 行。查询源命中总量未知，合并批次可见数不得当作每个数据库/查询总命中或相加后的独立文献数。
- 登记 25 个研究条目：包括 2025 首版且 2026 更新的 Hallinan 数据质量研究，以及 GenST 的未来日期冲突条目。它们不是“25 篇已发表 2026 新方法”。登记只在此子集做显式标识去重，需主注册表统一去重。
- 直接局部阅读 4 篇 arXiv 正文：Program-space Diffusion、DriftST、CHRep、HistoGPA；阅读 UTOPIA 和 DeepSpot-M 官方 README。没有实现复现、模型运行或真实数据分析。
- 从主代理保存的 Europe PMC 原始 API 的 abstractText 核验 7 篇摘要：UTOPIA、DeepSpot-M、GHIST+、Pixel2Gene、H2O、Morpho-FM、SQUALL。引用来源及原始 API 见各 JSON 条目 abstract_verification。
- 仅搜索引擎返回的条目标为 discovery_only。即使索引返回长正文，也不升级为已读原文；正文细节保持 claims_unverified。abstract 已核验只支持作者摘要主张，不支持详细切分、定理或实现的核验。

## 最应影响后续比较的已读证据

| 研究与原文位置 | 可确认的原文事实 | 对本项目的含义/审计疑点 |
|---|---|---|
| [Program-space Diffusion](https://arxiv.org/html/2608.14330v1)，§3 Dataset/Gene selection/Evaluation，HTML L135–145；Table 1；§4 L169–172 | 作者采用患者留出并在训练折拟合 cNMF；基因选择叙述包含各切片 HVG union 与拼接数据排序；明确仅一个 HER2+ 队列，未建立跨队列和生物用途证据 | 程序空间生成已有直接先例。训练折 cNMF 是支持证据；基因面板及归一化拟合边界仍须源码审计。不能将面板开放性直接指控为已证实泄漏 |
| 同文 Table 1、Fig 1–2，L145–168 | 同一 STEM 的不同归一化目标给出明显不同 PCC；以匹配 Pearson 目标比较时程序空间收益有限，计算效率更突出；Top-M 按实现 PCC 排序 | 归一化改变估计对象；Top-M 最易预测基因与预设生物终点须分开。跨方法归一化/面板配平应作为设计前检查 |
| [DriftST](https://arxiv.org/html/2607.04740v1)，Appendix A Table 5 与后续段落，L253–269 | 叙述为 leave-one-slide-out，同时写 HER2ST 仅报告 SPA138、肾仅报告 NCBI697；HER2ST 为 36 片/8 患者；两 Xenium 为各单张切片内 5 个水平带交叉验证；HMHVG 按 all spots 统计 | 摘要中跨平台优势不能扩展为患者外泛化已成立。来源/患者独立性、面板训练边界与完整外层结果需要复核。不能用其报告的四套数据数量替代独立患者证据 |
| [CHRep](https://arxiv.org/html/2604.21573v1)，§II 校正模块 L153–167；§III-A/B/Table I L169–215 | held-out slide 排除于 gallery/校正训练之外；采用切片留出；cSCC 明示患者重复切片。相关性改善并非各数据上 MSE/MAE 均改善 | calibration 是预测偏差校正，不能从名称推断概率覆盖。训练 gallery 清晰是支持证据；患者分组及估计误差仍要另外评价 |
| [HistoGPA](https://arxiv.org/html/2607.24364v1)，Experimental Setup L160–166，Comparison L170–171 | 1500 HVGs 由训练集选择；gene prior 不用验证/测试 RNA；Top50 由每测试切片实测方差选择；20 次种子；沿用两套 slide split；并非所有癌种领先 | 固定全基因面板与测试适应子集应分开。20 个随机种子不增加患者样本量。组织间非一致收益提示保留失败亚组 |
| [UTOPIA README](https://github.com/kaitianjin/UTOPIA)，Input data L197–248；已核验 Europe PMC 摘要 | README 要求 ROI 配置、表达/细胞标签及校准；摘要宣称多尺度置信度与 FDR 控制 | 多尺度可信度已有实质竞争者。必须读全文/定理，核实校准单位、空间依赖和跨患者适用条件；当前不能声称理论保证已通过审计 |
| [DeepSpot-M README](https://github.com/ratschlab/DeepSpotM)，模型/教程/许可 L180–183、L233–240、L265–272；已核验 Europe PMC 摘要 | 基本接口从 H&E 与固定 gene queries 预测；摘要另含单切片 test-time adaptation。README 说明部分 atlas 用癌种微调版，教程为 released base model；代码与权重分许可证 | H&E-only、适配和 atlas 结果需要分别登记信息预算及版本。生成 atlas 不构成独立实测验证。不可假设下载基本权重即复现所有 atlas 结果 |

上述均是 D1 作者报告或实现文档，尚无本项目 D3 独立实证。表中风险由文字产生，是明确标识的审计推断，不是已复现的失效。

## 任务图谱增量

1. **spot 基因表达预测**：HyperST、CHRep、HistoGPA、STAG；HistoPrism 强调 pathway 评价；privateST 的主要轴是隐私计算。架构/信息预算不同，需全文再分层。
2. **生成或程序空间估计**：Program-space Diffusion、DriftST；GenST 时间/版本待核；SPARC 的输出主要是程序活动而非完整基因矩阵。生成分布、表达点估计和程序评分不可用一个 PCC 排名替代。
3. **基因先验与大规模预训练**：Morpho-FM、DeepSpot-M、SQUALL、H2O、STORM、BRIDGE、PaSTel、SciCore-Omics。须逐一核验训练语料、基因/图像 encoder、目标域重叠及额外语言/分子监督。数据规模本身不证明算法差异或泛化。
4. **cell 与参考/同样本分子重建**：GHIST+、Pixel2Gene、TissueFormer、GC-MoE；Spaceland 属稀疏 ST 辅助 3D 重建。GHIST+ 的 TMA anchor/异面板补全与独立新患者 H&E-only spot 预测应分别设契约。GHIST+ 是 GHIST 后续独立研究，不静默合并为旧论文版本。
5. **可信度/测量质量**：UTOPIA；Hallinan 2026 v2 是既有数据质量研究更新。STimage 2026 正式版与最新基准由其他代理统一审计，本子表不重复抄录为独立证据。

涉及程序空间、先验、校准、尺度或参考驱动的旧 A1–A3 仍按同一标准比较。发现先例意味着需明确剩余限制及不同解决方式，不自动淘汰。

## 版本与时间风险

- [GenST PMLR](https://proceedings.mlr.press/v316/wood26a.html) 可访问，但其 BibTeX 写 27 Sep 2026，晚于本次截止 18 Sep。保留可见元数据并隔离“截止日前已发表”计数。[较早 OpenReview PDF](https://openreview.net/pdf/e11e3b752a5d4411b4488c93dc1b86b4ccd7f0b5.pdf) 仅为已定位版本候选，需取得确切时间与全文比较后归谱系。
- Hallinan 的 [v2](https://www.biorxiv.org/content/10.1101/2025.09.04.674228v2) 标记 2026-02-19；不能将 2025 首版与 v2 算两项独立支持。索引提到新 COAD/平台比较，变化未读原文确认。
- Pixel2Gene 的 DOI 采用 PubMed/Crossref 支持的 707168。[作者实验室列表](https://transgen.med.upenn.edu/publications/) 中该标题链接出现 707167，与 REMAP 条目碰撞；记录为链接元数据问题，不跟随错链合并。
- DeepSpot-M/DeepSpot 为相关后续研究；H2O README 的近似改写标题不自动创建新研究族。
- 当无法查证具体贴出日时，JSON 保留月/年粒度并列未知；不得把 DOI 内日期等同公开日期。

## 访问限制与遗漏队列

bioRxiv/medRxiv 多个直接 open 为 403 或不可访问；Pixel2Gene PMC 遇 captcha；HistoPrism OpenReview PDF 要浏览器验证；HyperST CVF 与 STimage Nature 页面本轮直接访问错误。未绕过这些限制。Europe PMC 摘要提供另一公开可用证据层，但不能替代全文/补充材料。

未完成：各研究前/后向引文追踪、预印本到正式版全谱系、2026 九月增量穷尽检查、NeurIPS/MICCAI/ICML 库的完整来源查询、患者和原始 accession 映射、代码许可证逐文件核验、预训练污染、基准公平性和定理审计。尚有 HEiST、SPADE、COSIE、cross-modal distillation 等发现线索未深读；它们未在本子表冒充审计完成。主代理接口/其他代理的注册表应保留这些线索。

18 个查询预算已用完；本轮仍持续发现新方法与任务类别，明确**未达到检索饱和，不做“无人做过”判断**。下一步优先取得 UTOPIA 全文及假设条件、核验上述四篇正文的切分/预处理代码，并将这些竞争者纳入公平候选比较，随后开展有日期的增量轮次。
