# 方向决策节点增量核查：2026-09-19

主代理整合补记：以下访问/未合并状态描述检索子任务完成时的快照。随后新增条目已写入extractions/direction_20260919.json并合入统一登记（62条）；六项操作也映射至search_direction_20260919.jsonl，未新增网络请求。当前决策材料见outputs/DIRECTION_DECISION_20260919.md，本文不作为自动执行队列。

执行窗口：2026-09-19（Asia/Shanghai；本地读时10:34）；服务方向决策，不替代统一检索冻结。执行前重读PLAN v0.6、STATE及本项目候选材料。预算及实际：2/2关键词查询、4/4主站读取；无数据、源码、权重下载，无训练、安装或第三方代码执行。本文是本子任务唯一新增文件，共享注册表和PLAN未修改。

## 对推荐的影响

维持“**N1收窄后优先证伪，N3为备选**”的研究优先建议；没有证实缺陷，没有选择主线，没有成立的新方法。

N1须精确表述为：患者/来源背景是否改变模型学到的局部形态—表达关系，使未见患者上的局部空间排序或表达校准失真。**不能仅以患者表达均值不同解释所有PCC收益或损失**：HistoGPA原文明确每张测试片内按spots计算每基因PCC；向一张切片的所有预测加同一常数不会改变该PCC。这是指标代数性质，不是本项目真实数据结果。需要分别检验局部排序、绝对/归一化表达误差和患者背景，避免把均值偏差当成局部信息缺失。

HistoGPA已直接使用全片上下文调节局部形态与基因先验，必须作为N1/A1机制比较对象。其存在不淘汰方向，但“加入患者/全片上下文”本身不能立原创性；其结果也不能证明新问题已被完全解决。公平且患者独立的简单模型或原方法若足以解释/修复损失，应停止该问题上的新算法开发。

N3新增了比泛泛“不确定性量化”更直接的竞争线索：ISBI2026作者接受稿摘要已宣称conformal校准、空间转录组、协变量迁移及亚组公平性。正文条件未读，故既不能认可这些保证，也不能继续仅以UTOPIA/STimage界定竞争范围。下一次针对N3的读取应优先此稿的估计对象、患者划分、shift条件及基准；不因其存在自动否定N3。

## 本轮主站证据与阅读深度

|来源/既有关系|实际读到的事实|影响与未核项|
|---|---|---|
|[HistoGPA，arXiv:2607.24364v1](https://arxiv.org/html/2607.24364)，页面显示2026-07-27；既有study_id=`histogpa_2026`|局部正文：§Method、§Experimental Setup，web视图L97–166。全片上下文调节局部特征及基因先验；采用HistoPrism的两套slide-level配置，训练端1500HVG；每片内计算基因PCC，top50按测试片实测方差选择；验证损失选checkpoint。|此次为回核而非新增研究。患者映射/实现/强基线信息配平未核；不能称已证明患者迁移或病人背景解耦。保留其全1500面板及训练端筛基因设计，不能把top50选择扩大成全流程泄漏。|
|[Towards Spatial Transcriptomics-driven Pathology Foundation Models，arXiv:2602.14177](https://arxiv.org/html/2602.14177)，既有META0309|主站成功返回题名和744行页面元信息，但本次合并响应未展示正文内容。搜索摘要出现SEAL及OOD主张，仅作线索。|本轮没有完成正文阅读，不上调其阅读层级；不能据片段提取具体训练/患者/外部验证事实。|
|[Uncertainty Quantification for Multimodal Generation in Cancer Ai，UCL作者接受稿页面](https://discovery.ucl.ac.uk/id/eprint/10227128/)|主站摘要/元数据：Samiran Dey、Ruby Wood、Partha Basuchowdhuri、Sanjoy Kumar Saha、Tapabrata Chakraborti；ISBI2026，会议日期2026-04-08至11；页面DOI为10.1109/isbi61048.2026.11515703。摘要主张conformal生成不确定性校准，列TCGA/CPTAC/STImage及covariate shift/亚组分析。页面给出276kB接受稿入口，未读取PDF。|当前literature/manifests未查到该题名、DOI或页面ID，作为新增正式来源条目候选，尚未合并注册表或核完整版本谱系。仅作者摘要主张；输入、估计对象、患者独立性、数学条件、代码/许可和真实效果未知。不能把该论文当作保证已经成立的实证。|

N3当前已审的直接竞争方法仍为UTOPIA和STimage，条件与区别沿用`b02_uncertainty.md`；本轮未重新读取它们的正文，也未改变原记录。UCL新条目使“最强对手仅有两项”的说法不可维持，但现有阅读不足以排名三者。

## 完整操作日志

检索引擎为当前`web.search_query`；没有日期/域过滤参数，查询含2026，人工只用primary sources核实。时间范围意图是截至实际检索日2026-09-19的方向相关增量，并非将索引日期当发表日期。

|ID|类型|完整query或URL|实际结果/读取层级|
|---|---|---|---|
|DR-Q01|关键词|`histology spatial gene expression prediction patient specific shared domain generalization 2026 disentangle`|与Q02同批返回27个展示URL；工具未分别提供每查询命中总数或完整排名，不能给数据库命中数。|
|DR-Q02|关键词|`histology spatial transcriptomics prediction uncertainty conformal cross patient 2026 UTOPIA STimage`|同上；片段只用于定位，二手百科结果未作证据。|
|DR-R01|主站读取|`https://arxiv.org/html/2607.24364`|成功；正文方法及实验部分读到L185，未完整审读全文/补充/代码。页面明确v1。|
|DR-R02|主站读取|`https://arxiv.org/html/2602.14177`|成功但合并工具输出只展示页面元信息；未获得可在本轮审读的正文段落，不把可访问写成已读。|
|DR-R03|主站读取|`https://discovery.ucl.ac.uk/id/eprint/10227128/`|成功但合并输出只展示页面元信息；为读摘要执行下一行单独读取。|
|DR-R04|主站读取|`https://discovery.ucl.ac.uk/id/eprint/10227128/`，lineno=25|成功；75行主站全文展示，其中L28–47为题名、作者、摘要、会议/DOI和接受稿状态。预算到此用满，没有继续打开PDF。|

上述响应在本次工具会话可追溯，未另存全文缓存；本文记录URL、实际可见窗口和读取限制，不提供并不存在的缓存hash。27个展示URL不是27篇纳入文献，更不是27个新增研究族。

其余相关检索线索：STAG（既有`stag_2026`）、Morpho-FM（既有`morphofm_2026`）、GenAR（META0018）、PSSD（META0014）仅再发现；未新增正文证据。检索还返回[STevs的CVPR2026主站PDF](https://openaccess.thecvf.com/content/CVPR2026F/papers/Liu_Predicting_Gene_Expression_in_Spatially_Resolved_Transcriptomics_Across_Samples_Through_CVPRF_2026_paper.pdf)与[Cross-Slice Knowledge Transfer，arXiv:2603.22821](https://arxiv.org/abs/2603.22821)，均未读取，不根据题名判为已解决N1/N3。其与全部元数据队列的族级去重尚未完成。

## 未变与停止边界

本轮没有独立患者失败结果，没有证明任一方向无人研究，也没有达到检索饱和。N1和N3都只能进入可审查的研究优先选择；主线由用户决定。A1–A3继续冻结，不凭语义相似重新启用。若N1损失只由切分/预处理修复或强表示解释，则不能包装为实质新方法；若N3在同信息预算下已被直接竞争方法解决，则应缩小问题或返回候选比较，而非机械添加新模块。
