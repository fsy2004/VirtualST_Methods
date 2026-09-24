# 奠基方法、竞争方法与基准审计：首轮开放版

检索/访问日：2026-09-18。服务 PLAN 阶段 1 的任务分类 S1 与候选缺陷核查 S2。本轮采用 deep-research 技能；完成 18 条定向网页查询和原站阅读，14 个研究条目写入 `work/studies_foundations.json`。这不是完整系统检索或证据冻结。未训练、未下载数据/权重、未复现任何方法；全部经验结果仍为作者报告。网页查询合并返回结果，因此日志明确区分每批可见条目数与未知的每条查询/数据库总数。

## 直接影响本项目设计的发现

### 基准自身也必须审计

[Wang et al., Nature Communications 2025](https://www.nature.com/articles/s41467-025-56618-y) 提供 11 个方法、5 个 SRT 数据集的跨用途比较，但其方法纳入截至 2024-01，且排除了当时难运行的 BLEEP 等方法。不能由此确定 2026 竞争方法集合或最终优劣。

| 原文锚点 | 可确认事实 | 本项目判断与尚缺证据 |
|---|---|---|
| Methods → Gene expression prediction，第 4 段；HTML 原站提取行 310 | 默认图表选择四折中测试表现最好的模型，原文含 “using the test set” | 存在测试结果参与结果选择。需全折复算；尚不知它使各项效应改变多少。 |
| Methods → Datasets and pre-processing；Gene expression prediction 后部 | HVG/出现频率涉及 all tissue sections；HSG 同时要求训练和测试集稀疏度条件 | 需分离训练独占面板、事后评估子集与利用测试信息选靶标。 |
| 同节第 1–3 段 | HER2+/cSCC 对同患者切片分组；Kidney 把单片划四区 | 前者有患者隔离；后者支持片内预测，不能当四个独立患者。 |
| Results → Spatial resolutions and gene matrix sparsity influence methods’ performance；Supplementary Figs. 7–13 的主文描述 | 作者观察部分模型 Visium 预测接近常数，以及跨亚型/分辨率性能下降 | 是需复核的失败线索。平台稀疏度解释未被独立隔离；不能据此宣布所有空间模型失效。 |

该文也报告不同用途排名不一致（Results 开头、Fig. 2），说明新方法应围绕估计对象设置终点。上述审计并不否定该基准价值；它决定哪些分析可借用、哪些必须重新设计。代码由原文指向 [HEtoSGEBench](https://github.com/SydneyBioX/HEtoSGEBench)，本轮未运行。

### BLEEP 的切片留出不是已经验证的严格患者外泛化

[BLEEP 原论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/df656d6ed77b565e8dcdfbf568aead0a-Paper-Conference.pdf) §3.1（PDF pp3–4）写明：四个连续肝组织切片先进行四片 top-1000 HVG 的并集和 Harmony，再留出 slice #3。本轮读到的描述未建立独立供体映射。其 §3 和 Fig. 1 的推理依赖参考表达库。

这属于 D1 文档事实；其导致多大偏差、严格交叉拟合是否改变方法优势，需要重跑才能回答。检验方案应同时比较原协议和训练独占协议，并把供体独立性、参考缺失与配准误差分别登记。不能把它已经观测到的表达变异保持等同于患者条件分布校准。

### HEST 的版本与基因选择边界必须分开登记

[HEST 2024 原论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/60a899cc31f763be0bde781a75e04458-Paper-Datasets_and_Benchmarks_Track.pdf) §5.1–5.2：患者分组切分；预测 top-50 normalized-variance genes，选择描述使用 all samples；PCA/ridge 是重要低成本基线。这里有患者切分保护，也有待核查的面板选择边界。不能用前者代替后者。

[官方 README](https://github.com/mahmoodlab/HEST) 当前写 1,276 paired samples，而发表版写 1,229。README 的 v1.2.0/v1.3.0 更新及日期为 03.04.26 的榜单应作为资源版本，不单独算新研究。许可声明为 CC BY-NC-SA 4.0；各上游来源仍需核查。仓库提示完整资源超过 2 TB，本轮未下载。原论文 §3.4 说明公开配准信息有格式/质量问题并实施重新配准，这是数据审计入口，尚不是本项目测得的误差幅度。

## 公平比较必须先分任务和信息预算

| 类别 | 本轮来源示例 | 最低比较约束 |
|---|---|---|
| H&E → 原测量尺度 spot 点预测 | [ST-Net](https://www.nature.com/articles/s41551-020-0578-x)、[Hist2ST](https://pubmed.ncbi.nlm.nih.gov/35849101/) | 固定患者、图像尺度、基因面板、预训练资源与拟合边界。 |
| 图像查询 + 表达参考重建 | BLEEP；[OmiCLIP/Loki PredEx](https://www.nature.com/articles/s41592-025-02707-1) Results → Loki PredEx | 参考库可用性、来源、基因覆盖、与测试来源重叠单列。 |
| 零 RNA 提示预测 / 部分目标 RNA 提示补全 | [STPath](https://www.nature.com/articles/s41746-025-02020-3) Fig. 2e–g | 0% 与 5–20% prompted spots 分赛道；提示后的增益不能解释为 H&E-only 增益。 |
| 生成条件表达 | [Stem](https://arxiv.org/abs/2501.15598)、[STFlow](https://proceedings.mlr.press/v267/huang25t.html) | 生成/变异保持已有先例；样本逼真、点预测准确、校准覆盖分开验证。 |
| 表达补全后再学习图像预测 | [SpaRED/SpaCKLE preprint](https://arxiv.org/abs/2407.13027) | 补全拟合边界、观测值与补全值、测量真值与模型目标分开。 |
| dense/super-resolution extension | [HisToGene](https://www.biorxiv.org/content/10.1101/2021.11.28.470212v1) | 更密集位置不自动提供更高真实生物分辨率；匹配尺度或正交验证另审。 |
| bulk 监督的空间化 | [HE2RNA](https://pubmed.ncbi.nlm.nih.gov/32747659/) | bulk 预测与选定 CD3/CD20 检查不能代替全基因 spot 真值。 |
| 配准、组织标注、细胞组成估计 | OmiCLIP/Loki 的其他模块 | 输入与真值不同，不把所有验证数据集数累计成 spot 表达验证数。 |

ST-Net 原论文 Results（作者版 PDF pp1–2）已做 23 患者 leave-one-patient-out，并在一个外部乳腺样本的两片上检验；这反对“早期方法都只有切片随机划分”的笼统说法。该外部样本的两片仍不构成两个患者。作者对表达噪声与平滑的观察是测量模型审计入口，不证明平滑后的值更接近生物真值。

STPath 明确描述 HEST/STimage-1K4M 按来源去重及下游集排除（Results → A foundation model for ST-pathology），应把它作为需要独立核查的防污染措施，而不能先判定重叠。其 HEST 评价改为不微调的统一模型；不能直接和原 HEST 按任务训练的排行榜数值拼接。作者在 Discussion 承认 CCRCC 等器官表现仍有限，但把原因归于数据不足尚属解释。

## 缺陷登记：目前支持到哪一层

| 候选问题 | 当前证据类别 | 反证/替代解释 | 能够改变结论的下一步 |
|---|---|---|---|
| 评估协议可制造表观收益 | D1 原文存在测试参与选择和全数据预处理；偏差大小未知 | 有些步骤可能为预先固定面板或明确 transductive 目标 | 原协议 vs 严格患者/训练独占协议；固定其他条件。 |
| 跨平台/稀疏度下收敛或泛化失败 | D1 2025 benchmark 作者观察 | 实现、损失输入尺度、基因选择可解释；新基础模型可能已改善 | 少量来源清楚的开发患者，多方法同信息预算重跑。 |
| 参考覆盖限制 | D0 理论风险 + D1 参考依赖任务契约 | 好的参考迁移可能足够；现有检索机制不是自动缺陷 | 预定参考缺失/错配扰动、无参考统计基线。 |
| 可见组成与隐含状态混淆 | D0 搜索假设 | 已有细胞级/多组学方法可能处理；本轮没找到足够独立实证 | 先定义状态与标注来源，再检索及核查真实患者案例。 |
| 稀有/低表达信息不足 | D1 benchmark 作者报告；真实测量也有噪声 | 技术零、低深度、基因面板规则可造成困难 | 分层测量可靠性和计数噪声检查，不宣称全部为图像不可见性。 |
| 不确定性或生成值是否可信 | D0 本项目未审计校准；生成与分布损失已有先例 | 已有 STimage/生成模型可能提供相关评估 | 补读 2026 STimage、Stem/STFlow 全文和校准端点；不能称无人研究。 |

本轮不存在 D3。本表 D1 来自各原作者或基准作者的观察/协议；多个方法共用公开队列，尚未建立可称 D2 的来源独立性。当前不推荐唯一主线，也不否决冻结的 A1–A3。

## 版本、同名与覆盖缺漏

- HisToGene 的 2021 bioRxiv 与后续文献提及归于同方法；正式发表状态尚待核查。THItoGene 的 issue year=2024，online-first 日期未核对。
- BLEEP 是 NeurIPS 2023；不能沿用某二手参考中 2024 的年份。
- SpaRED arXiv v1/v2 已核对；2025 `10.1016/j.media.2025.103754` 题名和作者顺序变化，暂连 possible_same_study，待原站明确谱系再合并。
- STPath 和 STFlow 有相近作者但目标/论文不同，暂不合并。
- STimage 预测器（早期 bioRxiv `10.1101/2023.05.14.540710`，2026 Nat Commun `10.1038/s41467-026-68487-0`）≠ stImage R 整合包 ≠ STimage-1K4M 数据集。2026 预测器交主代理/2026检索组继续。
- CAMEO 仅定位 [OpenReview G85Ie5bgji](https://openreview.net/forum?id=G85Ie5bgji) 和 [官方 CAMEO-Breast dataset card](https://huggingface.co/datasets/theislab/CAMEO-Breast)。OpenReview 正文/状态访问受阻；尚未确认为表达预测竞争方法，不进入性能表。
- DeepSpaCE、EGNv1/v2、TRIPLEX、SEPAL、mclSTExp、iStar/XFuse、STAGE、SCHAF、细胞级方法仍需各自一手全文/补充/官方实现审计。本轮没有把其二手架构描述转成已核实方法事实。
- 新发现的 2026 assessment（Bioinformatics Advances `10.1093/bioadv/vbag202`）、GenST/PMLR316，以及检索偶遇 H2O、TissueFormer、Morpho-FM 等线索交主代理；未将片段性能主张列为证据。

## 引文追踪状态和下一轮最小工作

后向 seed：Wang2025 References 8–20、33–45；BLEEP §2/参考文献；HEST 引用/Appendix；STPath References 17–30；OmiCLIP References 59–62。已从这些 seed 定位若干方法，尚未逐条筛完。前向索引追踪未完成；本轮是定向搜索，不把搜索引擎相似结果称为引文追踪完成。

优先补读官方补充与实现中切分/面板/模型选择代码；核对版本谱系和跨资源 accession–patient map；随后才以最少真实开发数据检验缺陷。连续增量轮次尚不存在，未评估饱和。原站访问限制、超大小限制及每条完整查询保留在 `literature/search_foundations.jsonl`。
