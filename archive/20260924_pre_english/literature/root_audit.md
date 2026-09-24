# 主代理交叉核查：基准与廉价替代解释

检索日：2026-09-18；本文件只报告来源证据及审计判断，不报告本项目实证。

| 研究/深度 | 原文锚点与观察 | 对本项目的影响与待核实 |
|---|---|---|
| STP-Bench v1 / full_text_partial | [2026-09-05 预印本](https://arxiv.org/html/2609.05956v1)，Results performance benchmark、Methods training/evaluation、HMHVG selection、Cell type deconvolution。作者统一部分编码器后发现模型排名变化；HMHVG 用全部切片构建；部分模型保留原生编码器；去卷积汇总排除了所有预测模型表现都很低的样本。 | D1：不能把其“统一”理解为所有因素配平，也不能直接复制该筛选/排除流程作确认协议。优先设置相同编码器的 ridge/线性基线；审计其实际配置后才复用。患者映射、早停内外层分离和预训练污染尚未核实。其批评既有基准未评生物用途的说法还需与 2025 基准对读。 |
| Independent benchmark in skin / abstract | [DOI](https://doi.org/10.64898/2026.09.07.749926)，Europe PMC PPR1315883 摘要（API-EPMC-ALL）；bioRxiv 原站访问失败。作者报告皮肤单细胞预测和细胞结构恢复有限，ridge 可匹配或超过复杂方法。 | D1/摘要：这是邻近的细胞级任务；不能直接推成 spot 任务不可能或全部组织失效。需要全文、患者映射、配准与基因面板审计，尚不能合并为独立跨研究实证。 |
| Lightweight single-patch baseline / full_text_partial | [BMC Bioinformatics 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13466082/)，Methods dataset preparation，Table 1。肝样本为单一供体连续切片；HVG union 与 Harmony 在描述中先于切分；基线部分数字引用 BLEEP。另有乳腺患者划分。 | D1：强调低成本对照的必要性，但论文数字不是统一重跑的完整证据。Moran's I 在 Methods 用表达计算；不能把它当作已测得的 H&E 信息量或因果机制。乳腺新增实验也不自动证明肝训练模型零样本迁移；需逐场景核实。 |
| 2025 translational benchmark / full_text_partial，主代理独立核查 | [Nature Communications](https://doi.org/10.1038/s41467-025-56618-y)，[Europe PMC fullTextXML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11814321/fullTextXML)，Gene expression prediction 与 dataset preprocessing。默认用测试集表现选择最佳折；HVG与高稀疏基因筛选描述涉及全切片/测试集。 | D1：按原文可确认选择规则；这不等于已经量化偏差，更不支持否定全部研究结果。后续用训练独占基因规则和全体预定外层患者结果比较；不复用最佳折作为无偏基准。 |

截至本轮没有独立运行任一基准；没有据上述观察定量估计泄漏造成的乐观幅度。可审查的共同问题是：复杂方法带来的增量能否在相同表示、信息和训练边界下保留。这个问题本身也已有研究，尚不足以构成新算法贡献。

## 追加核查（同一检索轮次，非独立增量饱和轮）

- [STimage 正式版](https://www.nature.com/articles/s41467-026-68487-0?error=cookies_not_supported) 的原站发表日为 **2026-01-16**。Results “Prediction uncertainty can be quantified for each gene” 与 Methods 的NB/ensemble分解表明其已估计数据与模型不确定性；这不自动等于患者迁移下的区间覆盖保证。Code availability 声明 BSD 3-Clause；实际仓库版本未核验。已补入STimage独立条目，与同名资源/工具分开。原文也承认Hist2ST的分布建模，不采纳“此前全部工具仅点预测”的笼统说法。
- [2026 DeepHis2Exp assessment](https://doi.org/10.1093/bioadv/vbag202) 的公开XML已取得，局部读§3.2、4.1、4.2：报告若干跨来源技术变化下性能下降；部分HVG从all samples选择，ID按sample留一。它增加作者层面的对照证据，但来源患者映射及与既有benchmark数据重叠未核实，仍为D1，不能升级独立复现等级。

## B02后续限定

2025基准的“默认测试选最佳折”来自Methods原文；本批同时确认TCGA段落描述按验证表现选fold，而公开Rmd可对输入中的多个fold求均值，上游RDS内容未知。现应表述为各任务的文稿与汇总路径尚未闭合，不能直接说所有结果都只来自最佳一折。STP-Bench当前固定源码有可核查的信息边界条件路径，但版本晚于v1论文且没有结果对应配置；详见b02_benchmarks.md。首版观察保留，当前主张强度按这次限定使用。
