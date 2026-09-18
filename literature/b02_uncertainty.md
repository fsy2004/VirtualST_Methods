# B02：UTOPIA / STimage 不确定性对象与保证条件审计

日期：2026-09-18；服务 PLAN v0.5 的 H-B02-1；状态：可审查初版。未改变 N3/A3 状态、未选择主线、未运行模型或他人代码。仅静态阅读，所有性能仍为作者报告（D1）。

## 本批实际阅读与版本

UTOPIA 正文通过 [Europe PMC fullTextXML / PMC12991153](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12991153/fullTextXML) 可取得；本批读取相关结果、Methods S11/S14–S18/S22/S23，以及 XML 内附的扩展图说明。外链 Supplement 1 PDF 为 2,439,309 bytes，未下载，不能称完整补充审计。此前 bioRxiv 403 不再构成正文不可读，但其独立图表/PDF仍未核对。

STimage 正文通过 [Europe PMC fullTextXML / PMC12917206](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12917206/fullTextXML) 读取结果中的 uncertainty/OOD 及 Methods 中数据、NB模型和不确定性分解。Supplementary Information 元数据为 72,227,480 bytes，超过本子任务 15 MiB 缓存上限，未下载；其他补充/源数据也未下载。

官方仓库本次默认分支最新提交：

- UTOPIA：`1649fbd3f480ef7c5a09eb09ab10e247be104a0c`，提交时间 2026-05-28T21:13:05Z。树 SHA `4dd1eb23462b51db0dc5032e2acba49257677a91`。
- STimage：`5a9696c3568a4f2728c96ed978bd60780eb437ec`，提交时间 2025-10-28T02:49:22Z。树 SHA `9cbe95ecfa1fb5a3b03d79d02aac3ca371d91187`。

这些是本次读取的代码锚点，不等于已证明与论文所有实验使用同一版本。两个树均返回 truncated=false；仅读取后文明确的 3 个源码文件，未遍历全部实现和 notebook。

## 对象、信息预算和结论边界

| 项目 | UTOPIA | STimage |
|---|---|---|
| 估计/报告对象 | 每基因、metagene 或细胞类别的阈值超过事件；conformal p 值经 BH 调整后变换为置信分数 | 给定 H&E spot 的每基因 NB 计数分布参数；多模型均值/方差分解；另有独立的细胞分类输出 |
| 不应混同的对象 | 分数不是后验存在概率，也不是表达值置信区间或参考扰动敏感性集合 | NB/ensemble 方差不是无模型假设的区间覆盖保证；细胞分类熵也不是基因表达覆盖率 |
| 训练/校准 | 有分子测量的 ROI 或来源样本；空间块/FOV 留出产生 surrogate 模型预测用于校准 | 配对 H&E/ST监督；模型间随机种子/编码器变化形成 ensemble；已读内容未建立独立conformal校准集 |
| 部署模式一 | 同一样本已测 ROI 向未测区域扩展；目标样本的 ROI 分子数据参与训练/校准 | 训练完成后模型接口输入图像 tile；参数/基因面板/预处理仍需全管线审计 |
| 部署模式二 | 胃 N1→N2 跨个体例：N1供训练及校准，N2 RNA隐藏；N1/N2 H&E联合聚类且使用内部未公开图像批次校正方法 | 报告外部样本、技术条件与组织的预测效果；这些经验准确度评价不自动建立迁移覆盖保证 |
| 理论条件 | Methods S16 将 cluster 内校准和测试数据可交换性作为条件；逐cluster进行BH | NB分布与基因独立建模假设、全方差分解；已读主文未给患者迁移有限样本覆盖定理 |
| 当前可支持的边界 | 具有明确误差控制目标的竞争方法，且已有跨个体经验示例；不能扩大为任意患者/平台迁移保证 | 已有概率分布建模及数据/模型不确定性量化；不能宣称本领域只有点预测，也不能从方差分解推断校准成立 |

UTOPIA Methods S17 将基因“存在”主要定义为 ROI 中归一至 [0,1] 后超过 0.05，细胞类别阈值为 0；用户可更改。这是特定测量与处理下的事件。低计数测量不等于生物学绝对缺失。Methods S18 的显示分数对 BH 调整值取对数再截断/缩放；分数大小不可当作生物真实性的直接概率。[原文](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12991153/fullTextXML)

## UTOPIA：保证与代码的具体锚点

### 原文明示和没有完成的证明审查

- **S14–S15**：校准需真实分子观测；ROI 内可变矩形块留出训练 surrogate，避免直接训练集回代。默认块宽度列表和保留组织簇多样性的规则属于该实现的经验设计。空间留出不是患者留出。
- **S16**：目标是拒绝阈值以下的原假设，作者陈述在可交换条件下经 BH 达到 FDR 目标；随后按组织图像簇划分，并假定簇内校准与测试可交换。**聚类相似不构成该条件的证明**。本批未核验相关引用中的完整定理，也未核验空间相关、cross-fold surrogate 与完整模型差异、多个簇/基因/尺度共同选择对保证的影响。
- **Results P39–P41 / S22**：跨个体胃实例不是“只在同样本内做过”；它有 N2 分子真值被遮蔽的经验验证。与此同时，S22 明确该例采用未公开内部批次校正图像特征后联合聚类，因此复现材料仍有实质缺口。**单次 N1→N2 示范不证明任意患者迁移可交换性或覆盖。**
- **S23**：CosMx 每个 FOV 作为交叉校准折；不能把 FOV 数当独立供体数。

原文出处为 [PMC12991153 XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12991153/fullTextXML) 的 section/paragraph ID；只把已陈述条件登记为作者条件，不替作者补充新定理。

### 已读官方实现

| 静态锚点 | 所见计算 | 意义与剩余验证 |
|---|---|---|
| [conformal.py L23–39](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/conformal.py#L23) | 对 null 标签的分数用负预测；超过null的校准标签给无穷；排序计数生成 p 值 | 计数针对阈值事件，未输出表达区间 |
| [conformal.py L53–63](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/conformal.py#L53) | 校准/测试分数后调用 BH 函数；BH细节在L3–21 | 是具体多重检验实现，不等于已验证其对实际空间相关结构的控制 |
| [conformal.py L67–97](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/conformal.py#L67) | 可由校准与测试预测的分位差计算 tolerance | 使用目标预测分布的适配操作；无需目标RNA，但须声明目标域信息使用及其理论条件 |
| [conformal.py L100–138](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/conformal.py#L100) | 逐簇计算；helper 默认开启批次修正，逐簇BH | 调用方/实际配置未读，不能声称所有论文结果都启用了默认值；跨簇、跨目标总体FDR未由此单函数建立 |
| [fdr.py L4–10、L12–49](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/fdr.py#L4) | 给定实测标签计算每张图的 realized FDP；绘图可只展示发现数≥mask的1%的阈值 | 这是经验实现FDP曲线，不能将单张图观测值直接说成跨患者期望FDR的验证 |

**需回核的具体一致性问题（静态发现，未运行）：**

1. XML 中 S16 的 FD3 使用的预测排序方向，与 `conformal.py` L25–28/L35–39 所编码的尾部方向不同；FD1 与 FD3 的指标记法也不一致。应先比较作者 PDF、原式及实现，区分排版/MathML 转换问题与方法定义问题。当前不据此宣布理论无效。
2. `get_adj_pvals` 的最小校准点跳过条件嵌套在 `if verbose` 内（L120–126）；静态控制流表明 logging 参数可能影响是否跳过小簇。未读调用方，未知实际实验参数，未执行复现，不写成已证实数值影响。
3. tolerance 引入的目标域预测分位校正、空间交叉拟合以及组织簇条件可交换性的组合，是否落在作者所引用原始有限样本保证的条件内，本批未完成证明核验。登记为假设/实现对应疑点，而非已经确定的理论缺陷。

### 当前 p 值函数的并列分数反例（解析推演，未运行）

固定上述代码版本，令一个簇的1000个校准观测和全部测试真值均为y=0，所有校准与测试预测均为0.5，null=0.05，tolerance=0。这是允许并列分数的可交换退化数据；选正阈值也避开y与null相等的边界。L35–39给所有分数-0.5；L27的side='left'计数为0，因此所有测试p值均为1/1001。相同p值经BH仍为1/1001，于q=0.05全部拒绝；实际所有null均为真，FDP=1。默认分位修正在该例中也产生0 tolerance。

这是由已读源码直接推演的极端反例，**未执行官方代码，也未证明论文数据出现该后果**。它说明当前具体函数的严格小于计数需要核查并列值处理，不能仅凭可交换性宣称对所有有限样本分布有效。它首先是实现/理论对应审计问题，不能直接当作N3实质方法创新成立的证据；作者PDF原式、调用链和相应文献理论仍须主代理回核。

主代理回核（B02-B15/B16）：已另取完整XML与上述固定版本源码，确认S16/S22文字、负预测分数、side='left'、BH单调调整及verbose控制流。对上述全部同分且全部null的构造，计数为0、原p值及BH后值均为1/1001的解析结论成立；默认分位修正在此构造为0。结论限于当前函数与构造条件。XML中FD1/FD3的指标与尾部方向疑点仍待PDF/作者原式核对，未将其判为完整理论被推翻。

## STimage：分布模型与迁移验证的边界

[Methods “STimage regression model” Par61](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12917206/fullTextXML) 以 H&E spot 估计每基因 NB 参数，描述了基因独立的模型假设。Methods “Uncertainty assessment” Par67–68 使用全方差分解：单模型内 NB 变异对应数据不确定性，模型均值间差异对应模型不确定性。文中使用多随机种子模型组合；种子不是新增患者。

[官方 `stimage/_model.py`](https://github.com/BiomedicalMachineLearning/STimage/blob/5a9696c3568a4f2728c96ed978bd60780eb437ec/stimage/_model.py#L36)：

- L36–77：由两个输出经 softplus/sigmoid 形成正的计数参数与 [0,1] 概率参数。
- L80–114：负二项似然损失。
- L184–249：以图像 tile 为输入，为每个基因设置参数输出头，并用上述损失编译。该接口自身不读取目标表达。
- 未读取 ensemble训练/预测脚本、图像预处理、外部预测入口和所有 notebook，不能声称已完成部署契约或论文结果复现。

原文 Results “Prediction uncertainty can be quantified for each gene” 与 “An ensemble approach improves uncertainty performance” 使用基因分布和多模型差异做示范；OOD章节有外部测量情境。Methods中的外部临床用途（Par94）还包含患者级嵌套CV的疗效分类。**这些是不同终点；临床分类验证不建立 spot/gene 概率区间在新患者上的覆盖。**本批所读 Methods 未发现独立的有限样本覆盖保证；未读补充不能写成全文断言“没有任何校准分析”。

## 对 N3 与 A3 的支持/反对证据（不作选择）

| 候选 | 支持其值得继续核查的证据 | 对宽泛新颖性/主张的约束 |
|---|---|---|
| N3：可部署拒绝/报告机制 | UTOPIA显示可靠性依赖空间尺度、目标粒度及测量质量，并有跨个体错误信号过滤案例；部署和可交换条件可具体审计 | “首次不确定性”“首次多尺度可信度”“已有方法完全无跨患者例子”均不成立。若仅对既有分数加阈值，需另证实方法差异；本批不能保证存在剩余可解决缺口 |
| A3：参考/容限扰动下的功能结论集合 | UTOPIA的阈值检验、STimage的分布/方差与A3敏感性集合在对象上不同，可避免错误合并 | 对象不同本身不证明创新或用途。A3没有依据就不能借用FDR/覆盖术语；必须先证明参考失配造成真实后果，且集合在合理扰动下不空/不无用。未读取旧实现、未重启路线 |

## 资源、访问与剩余工作

本批使用 **0/4 关键词查询、12/12 直接API/小文本读取**：5次 XML 读取、2次commit、2次tree、3次固定SHA源码。XML重复读取原因：第一轮 PowerShell title 提取适配错误导致只看到补充元数据，第二轮大输出截断后对 UTOPIA Methods 定向再读；均为成功响应，不是重复重试403。日志逐条保留。

收尾时按主代理要求，原样保留了已有工具响应（仅规范文件换行；无新增网络读取）：`work/b02_utopia_methods_response.json`（14,449 bytes）含选读Methods段落和公式MathML；`work/b02_uncertainty_code_response.jsonl`（21,352 bytes）含3份固定SHA源码的完整带行号响应。它们不是完整XML缓存，未补造未保留内容。前者数组索引3为S16，`formulas[0]`、`formulas[1]`、`formulas[2]`分别为FD1、FD2、FD3；索引6为S22。后者第1、2、3个JSONL记录分别为UTOPIA conformal.py、UTOPIA fdr.py、STimage _model.py。原始XML字节未缓存。

无原始数据、权重、安装或训练。当前工作服务证据分层，未产生真实数据验证结果。后续优先回核公式与代码方向、跨个体例的公开复现依赖、调用配置及理论原条件；需要新增预算的读取留待下一批，未悄悄超额。
