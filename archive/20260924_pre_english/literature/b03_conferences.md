# B03：五项会议线索的原文与版本审计

截止2026-09-18；服务H-B03-1。实际使用4条关键词查询、18次直接读取（含5次初始HTML视图、5次指定段落视图、5次完整HTML缓存、3次版本页），共22条操作，日志见`search_b03_conferences.jsonl`。5项均由发现层推进至`full_text_partial`，未审代码或复现。访问的是作者在arXiv公开的原文，未绕过CVF访问限制；会议版与预印本逐字/结果对应仍未完成。未新增研究族。

初始web视图只显示选定窗口，后续完整HTML请求用于本地逐段审读和保全；它们分别计请求，没有将缓存命中伪装成新增独立来源。web响应原样保存，HTML SHA256与本地逐行文本保留于`work/b03_conferences/`，不推送全文。新增HTML共1,588,944字节，低于15MiB上限；检索/正文总缓存大小由本轮验证记录核算。

## 版本关系

|现有study_id|本轮原文|日期及谱系边界|
|---|---|---|
|FEAST_CVPR_2026|[2603.25247v1](https://arxiv.org/html/2603.25247v1)|2026-03-26；标题/五作者匹配CVF索引；未另查最新版历史|
|PIXNET_CVPR_2026|[2503.01347v4](https://arxiv.org/html/2503.01347v4)|[版本页](https://arxiv.org/abs/2503.01347)：v1 2025-03-03，v2 08-02，v3 11-24，v4 11-25；属于2025预印本—2026会议谱系，不能算2026首次出现。旧版正文差量未审|
|CPNN_CVPR_2026|[2603.18461v1](https://arxiv.org/html/2603.18461v1)|[版本页](https://arxiv.org/abs/2603.18461)只有v1，2026-03-19，注明CVPR2026接收；标题/五作者一致|
|SCFM_ADAPTATION_CVPR_2026|[2603.19766v1](https://arxiv.org/html/2603.19766v1)|方法名HINGE；[版本页](https://arxiv.org/abs/2603.19766)只有v1，2026-03-20，注明CVPR2026接收；不是另一个新研究|
|CROSS_MODAL_DISTILLATION_CVPRW_2026|[2604.09076v1](https://arxiv.org/html/2604.09076v1)|2026-04-10；标题/四作者匹配，关联META0357/0360；未另查最新版历史|

## 改变比较条件的原文事实

### HINGE：未见切片与未见患者必须区分

[Appendix A.2](https://arxiv.org/html/2603.19766v1#A1.SS2)明确规定：HER2ST的A1–H1作为8张候选测试片，每折其余切片，包括该测试患者的其他切片，均可参与训练；训练池另留10%验证。因此此项结果是未见切片预测，不能直接支撑未见患者部署。这里是原文明确的设计，尚未量化它使性能改变多少，也不等于论文所有结果无效。

保留有利反证：[§4.1/A.3](https://arxiv.org/html/2603.19766v1#A1.SS3)明确在training slices上构造HMHVG，并与CellFM词表求交；不能将其基因选择说成已确认全数据泄漏。[§3.2](https://arxiv.org/html/2603.19766v1#S3.SS2)推理从全mask零向量启动，条件为H&E特征；逐步补入的是生成值，不能因“partially observed”字样误认它读取测试RNA。额外训练资源包含CellFM、UNI、CONCH；预训练重叠未知。主文按切片统计、3种子汇总；A.6单一seed描述与主文3seed对应尚未闭合。Kidney主文23片/22人，附录文字“23 patient samples”，不把samples直接等同23独立患者。[Appendix A.5](https://arxiv.org/html/2603.19766v1#A1.SS5)MERGE保留SPCS，目标平滑是否配平待代码审计。

### CPNN：已有组成参考方法与患者级评估

[§3.1](https://arxiv.org/html/2603.18461v1#S3.SS1)使用scRNA生成cell-type prototype，图像预测权重，加入跨模态尺度/偏置及cell2location去卷积一致性正则；prototype可在监督拟合中更新。故“组成约束/参考驱动”已有直接竞争方案，但预测权重的解释性仍需独立真值。

[§4.2](https://arxiv.org/html/2603.18461v1#S4.SS2)明确ST任务采用patient-level leave-one-out，并去掉spatial smoothing。CSCC参考来自GSE144240，HER2ST/STNet来自GSE176078；保留基因分别10,118/9,279/7,716。原文指出CSCC的scRNA与ST来自同患者，这使**留出患者的scRNA是否同时从每折参考中去除**成为具体未知项；本轮没有证明其存在参考泄漏。整体三套TCGA slide任务与三套ST patch任务应分列，TCGA的30患者验证集不能挪作ST验证说明。代码链接在正文，但版本/许可/逐折管线未审。

### FEAST：预测对象含SPCS平滑，注意力解释需额外证据

[§4](https://arxiv.org/html/2603.25247v1#S4)报告ST-Net/HER2ST/SCC，分别68/36/12切片和23/8/4患者；250高均值基因；训练与评估目标均为SPCS平滑表达；8折按slides描述，患者隔离是否实现未知。Table1基线数值引用MERGE，FEAST使用UNI2-h；声明相同split/预处理不等于编码器信息量或调参机会已配平。

[§3.3与§4.4](https://arxiv.org/html/2603.25247v1#S3.SS3)从正负attention差值构造新权重，展示组织形态/表达模式对应。本项目判断：该证据支持计算权重与预测关联，不足以把负attention认定为生物抑制或因果相互作用；需任务外正交证据，不能从消融提升推出机制。off-grid增加的是图像上下文，未见将pseudo-spots当额外实测RNA的描述。

### PixNet：尺度问题已有方法，源数据与估计对象仍须校对

[§3.3–3.4](https://arxiv.org/html/2503.01347v4#S3.SS3)输出密集map，再对指定半径区域求和，以spot标签稀疏监督；[Table5](https://arxiv.org/html/2503.01347v4#S4.SS2)有STNet 100μm训练、Visium HD 2/8/16μm测试。因此不能把跨尺度预测称为无人研究；密集输出本身也不证明细胞级准确性。

[§4](https://arxiv.org/html/2503.01347v4#S4)列STNet68片、HER2ST36片及两套各2片的HD资料；“brain cancer”数据名称和随后“Mouse Brain”源描述存在身份疑点，accession/供体须回源核对。正文同时出现UNI2-h预训练编码器与“entirely from scratch”，本轮不擅自选择一种解释；全数据高均值250基因描述的训练边界、患者分组及代码实现未闭合。Eq9空间求和针对log归一化标签的跨尺度含义需检查；这是估计对象问题，不是已证实数值失效。

### Cross-modal distillation：邻近的细胞niche任务

[§4–5.1](https://arxiv.org/html/2604.09076v1#S4)以scVI/NOLAN的表达派生niche监督UNIv2学生，输出cell niche logits/labels，非spot基因定量预测。16个Xenium数据采用**同片四横条、第二条留出**，有crop buffer、分区内邻域与训练端半径估计；不能把它写成跨患者验证。推理仍依赖cell位置与图像crop，其位置取得流程/上游teacher拟合边界未完全审计。

[§5.4–5.6](https://arxiv.org/html/2604.09076v1#S5.SS4)ARI/NMI主要是对teacher的一致性，作者称teacher为gold standard，本项目登记为模型派生参照。三套数据有表达派生cell-type标签一致性，卵巢数据另有病理标签probe；保留这些支持证据，且它们不自动成为独立患者上的表达真值。作者[§7](https://arxiv.org/html/2604.09076v1#S7)承认新组织需配对bridge数据；基线不使用RNA监督，故比较首先估计额外分子监督收益。

## 对候选和下一步的影响

- 明确的同患者切片训练事实支持把“部署对象与评估隔离层级不一致”列为待真实实验量化的问题；CPNN的患者LOO构成重要反证，不能概括整个领域都缺患者评估。
- 组成/参考与跨尺度候选必须对照CPNN、PixNet；已有方法不自动淘汰方向，也不允许仅改名宣称新颖性。
- FEAST平滑目标、HINGE基因面板与生成资源、CPNN参考患者、distillation监督强度分别登记，禁止跨任务PCC直接排行。
- 仍未完成：5份会议终版与预印本差量；PixNet v1–v4结果变更；所有代码/权重/许可和预训练污染；reference患者隔离、HD来源以及独立复现。不形成主线赢家或检索饱和。

结构化建议在`work/b03_conference_updates.json`，由主代理核查后合并现有5条，勿新增5个研究族。本文原文事实与本项目推断分开，全部独立实证状态为`not_performed`。
