# VirtualST_Methods 首版证据审查包

检索截止与本版日期：2026-09-18。项目位于 `C:\Users\fsy\Desktop\VirtualST_Methods`；[私有GitHub仓库](https://github.com/fsy2004/VirtualST_Methods)。这是阶段0建立与阶段1首版证据交付，文献检索仍开放；尚无新方法有效性、原创性或期刊适配完成结论。

## 已完成到什么程度

| 输出 | 实际范围与边界 |
|---|---|
| 研究记录 | 唯一分层PLAN、STATE、决策及检索/实验契约；不预先指定架构或数据组合 |
| 统一检索 | 55条定向网页查询；PubMed、Europe PMC、Crossref、OpenAlex等实际接口访问；合计142条查询/访问操作日志，失败和限流保留 |
| 元数据去重 | 994条接口观察→532个精确标识组，折叠462条重复观察；其中30组仅用于端点探测，不算主题纳入；研究族去重仍待完成 |
| 针对性登记 | 48条研究/资源/软件登记，17条读过正文局部；30条year=2026，但其中GenST有截止日后的正式日期冲突。不是48篇全文完成或48个独立算法 |
| 题名分流 | 475条初筛：219待全文、174背景、44暂定排除、38不确定。未关联主题队列题名待筛0；所有决定仍属暂定，无完整双人纳排 |
| 期刊要求 | 已将官方目标、作者/报告要求转成逐项检查，区分官方要求与本项目质量约束；未设任意总分或PCC门槛 |
| 旧方案保存 | A1–A3保持冻结；28个旧文件与历史3个核心校验值一致；没有读取详细实现、续跑或挪动旧结果 |
| 记录验证 | 8项身份/版本/绑定行为测试；475条初筛身份、48条登记字段、来源缓存hash核查。全部只支持记录正确性 |

532组元数据和48条针对性登记相互重叠，不能相加。11条初筛无DOI等标识，以非空规范化题名绑定，身份仍需补证。没有下载原始组学、WSI或权重，没有训练、安装、服务器计算或独立复现。

## 最先改变研究设计的证据

1. **先对齐任务和部署输入。** spot预测、超分辨率、目标RNA补全和细胞表达有不同估计对象。GHIST含固定参考场景，iSCALE含目标ST参与的重建和另行评估的新样本预测；其证据不能直接混为一个H&E-only排行榜。[GHIST原文](https://www.nature.com/articles/s41592-025-02795-z)、[iSCALE原文](https://www.nature.com/articles/s41592-025-02770-8)。
2. **更复杂模型的增量需要公平对照。** STP-Bench作者报告统一部分表示后排名变化，且简单线性方法值得比较；但该预印本的面板构建、样本排除和患者映射也有待审计。本项目尚未复现，不能据此否定复杂方法或声称已发现新机制。[STP-Bench v1](https://arxiv.org/html/2609.05956v1)。
3. **现有基准的部分流程不能直接成为本项目确认协议。** 2025基准原文默认使用测试表现选择最佳折，部分基因筛选涉及全体切片。本项目须在对应训练边界内选择并报告全部预定患者结果；观察到流程差异，不等于已经量化其偏差。[原文公开XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11814321/fullTextXML)。
4. **不确定性已有直接竞争研究。** STimage正式版已建模计数分布与集成不确定性；UTOPIA也构成需要查清的竞争线索。后续应比较目标、信息预算、校准条件与迁移限制，不能将“提供不确定性”本身当作新颖性。[STimage正式版](https://www.nature.com/articles/s41467-026-68487-0)、[UTOPIA官方仓库](https://github.com/kaitianjin/UTOPIA)。UTOPIA完整理论条件尚未取得和审计。
5. **期刊目标应落实为证据要求。** 官方强调重要用途、实质方法改进、验证及可复现描述。相关实例提供设计参照，不能替代本项目证据，也没有统一最低患者数或评分达标规则。[Nature Methods Aims & Scope](https://www.nature.com/nmeth/submission-guidelines/about/aims)、[Reporting standards](https://www.nature.com/nature-portfolio/editorial-policies/reporting-standards)。

这些主要是作者报告或原文流程观察（D1）；本项目没有已核实跨来源独立的D2性能缺陷结论，也没有独立重现的D3证据。组成/状态、可恢复性和分布迁移等仍是待检验问题。

## 候选与当前决定

A1（上下文信息）、A2（超越组成的表达增量）、A3（有限参考敏感性集合）仅登记，不获优先权。新增N1（表示与架构增量）、N2（测量尺度与估计对象）、N3（迁移下可靠报告/拒绝）也只是问题候选，尚不构成原创解法。候选链条、反例和停止条件见[候选表](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/candidates.md)。当前证据不足以推荐赢家，主线选择尚未提交。

本轮修正了两类记录问题：期刊组部分site过滤语法无效，保留原查询并补查；独立初筛复核回收4条暂定排除，保留全部原判断。没有据有利结果改研究终点，没有删除负面线索。

## 尚缺什么，下一步解决什么

- 来源覆盖未饱和：2026会议库、bioRxiv全年主题检索及前后向引文追踪不完整，访问受限不能写成已读。没有首轮证据冻结。
- 版本与全文：GenST日期冲突、STimage预印本谱系、GHIST/GHIST+边界以及重要结果变化需核验；先深读能改变候选判断的原文/补充/配置。
- 科学证据：患者/源样本映射、预训练重叠、同源数据重复、基线真实运行和缺陷后果均未独立核实。
- 下一批先登记有界预算，完成优先全文与信息预算审计，再列小开发数据的来源、大小、许可和最小否证实验。最终主线仍由用户在具体证据选项形成后决定。

研究范围和L0目标未改变；近期顺序及纠错已写入DECISIONS D004–D007。真实数据、理论迁移、模型设计及确认实验均尚未启动。

## 接续入口

[总方案](https://github.com/fsy2004/VirtualST_Methods/blob/main/PLAN.md) · [当前状态](https://github.com/fsy2004/VirtualST_Methods/blob/main/STATE.md) · [检索覆盖与缺漏](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/search_coverage.md) · [任务和证据图谱](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/evidence_map.md) · [期刊要求矩阵](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/nature_methods_requirements.md)

私有同步只包含方案、代码、配置、文献元数据及必要小型审查结果。全文响应保留在本地且有hash，仓库不含全文、原始数据、权重或凭据。当前私人协作不等于论文最终公开复现已经完成。
