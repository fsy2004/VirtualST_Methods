# 最终题名初筛有界一致性复核

日期：2026-09-18。复核者：journal_requirements。仅使用本地题名、筛查理由和标识，不新增网络检索，不改共享记录。这是初筛误差检查，不是双人独立完整纳排，也不是文献覆盖或科学有效性验收。

## 输入与机械核对

输入快照 SHA256：
- literature/title_screening.jsonl：21336834FD1F2205C081B72EB6C548F073F9BE278496FA8C15D7A59A47253EAB
- literature/screening_queue.jsonl：A5F63168FBA387EF8BF5F4134F8C775AA4B6468C93BF5B85B67962AB997A1FD8

检查结果：
- 初筛 475 行、475 个唯一 record_id；queue 532 行、532 个唯一 record_id。
- 初筛每条 ID 在 queue 均存在；screened_identifiers 与 queue.identifiers 的排序去重集合完全一致，0 不匹配。
- screened_titles 与 queue.titles 的排序去重集合完全一致，0 不匹配，0 空题名。
- 475 条全部 screening_depth=title_only，status=provisional_title_triage_not_final_eligibility。
- 11 条 screened_identifiers 为空：META0495、META0503、META0504、META0515、META0520、META0523、META0527、META0528、META0530、META0531、META0532。它们同当前 queue 的空集合相符，但这不构成持久身份核验；绑定保护需用题名及原始来源/查询锚点，避免仅依赖可重编号的 META ID。后续补 DOI/PMID 等，不以空标识相等自动合并。

## 人工题名复核范围

逐条阅读全部 48 条 exclude_out_of_scope 的题名与理由。其中 38 条为其他代理初筛，可称独立再看；10 条由本复核者初筛，只属于自检，不能计第二独立筛查者。还定向查看少量 context_review 条目以检查相似题名的决策一致性；其余纳入/不确定条目未逐条复核。

未发现某个题名明确写明“histology→spatial expression prediction”而被直接排除的明显核心方法漏排。但是，题名不能排除正文包含可用数据或方法组件；以下问题应保留裁决记录。

## 具体发现与建议

### 1. 相似研究/可能版本的筛查决定不一致（应优先复核）

- META0094 被排除：Integrated single-cell whole genome sequencing and spatial transcriptomics reveal latent intra-tumoral heterogeneity in ovarian cancer. DOI 10.1101/2025.10.08.676897。
- META0346 为 context_review：Integrated Single-Cell Whole-Genome Sequencing and Spatial Transcriptomics Reveal Intratumoral Heterogeneity in Ovarian Cancer. DOI 10.1158/2767-9764.crc-25-0795。

题名几乎相同，后者以配对多组学资源/正交参照为保留理由，前者以生物研究而非算法为排除理由。仅题名不足以确认同研究族或预印本—正式版关系，但两条使用了不同背景纳入标准。建议 META0094 暂调 context_review（或 uncertain）并加 possible_same_study 线索；核实作者/原文后决定版本关联，不能直接合并或重复计独立证据。

### 2. 背景材料的保留阈值尚不一致（是裁决问题，不是已证实的错误排除）

- META0029（MPN evolution + single-cell/spatial multi-omics）排除，而 META0330（肺癌谱系/可塑性 + spatial multi-omics）以组成/状态背景保留。
- META0059（卵巢组织质量 + multi-omics/AI综述）排除，而 META0031（子宫内膜癌 multi-omics/AI综述）以交叉领域线索保留。
- META0475（Spatial transcriptomics in plants）排除，而 META0468（neuroscience）和 META0482（glomerular diseases）以ST应用背景保留。

建议为 context_review 用一句一致规则：须注明它为哪个已登记问题提供理论、测量、可用数据或验证用途线索；无法仅由题名确定时暂 uncertain。物种/病种本身可以影响相关性，但不能无记录地变为硬排除条件。无需把所有广义组学综述都纳入核心方法表。

除 META0094 外，建议有界回收 3 条为 uncertain，等待摘要澄清：META0029（空间多组学的谱系/状态线索）、META0059（AI/多组学的组织质量测量线索）、META0475（早期ST技术/方法谱系线索）。这是统一保守初筛阈值，并非已经确认其符合全文纳入；没有其他明确核心方法漏排需要据题名强制回收。

### 3. 少数排除理由语气超过题名证据

例如 META0026 写“不涉及目标或邻近计算任务”，META0068 写“不是H&E空间表达/邻近组学推断”。这些判断可能合理，但题名只能支持“未见目标任务线索”，不能证明正文没有该内容。已有 title_only/provisional 标记降低了误用风险；建议后续统一把此类理由写成题名可支持的保守判断，最终排除再据摘要/全文决定。

## 结论边界

结构绑定检查通过当前快照；空标识条目仍需身份补证。48 条排除均已阅读，发现 1 组应优先处理的相似研究筛查冲突，以及背景保留标准和理由措辞的一致性问题。未复核全文、日期真实有效性、DOI归属、作者版本谱系或全部 475 条判断；不据本次检查宣称系统综述纳排完成。

## 主代理处理

采纳4条保守回收：META0094转context_review，META0029/0059/0475转uncertain；保留原decision/reason/screener于decision_history，登记root复核。META0094与0346只连未核实题名相似线索，不合并。以上输入hash指修订前快照；修订后身份重新核验。其余排除理由仍只应解释为题名暂未见相关线索，不是全文不存在相关方法的结论。
