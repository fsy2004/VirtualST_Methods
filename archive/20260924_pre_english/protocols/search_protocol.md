# 统一检索协议 v0.1

制定及首轮执行日：2026-09-18（Asia/Shanghai）；截止日同日。状态：首轮开放，尚未冻结。检索时间不限起始年；重点 2026-01-01 至截止日，并追溯奠基研究。

## 问题与纳排

核心：组织病理/H&E 到空间基因表达，spot 级预测。相邻任务（细胞级、补全、配准、超分辨率、生成、解卷积、参考驱动重建、空间多组学）纳入分类，不默认同一比较对象。纳入原始方法、相关基准/资源、能揭示失败和假设的研究；综述用于发现和追踪，不充当原始性能证据。

仅非空间 bulk 表达、预后分类等记录为邻近/排除并说明；搜索命中不足以纳入。无代码不自动排除；语言不限；无法访问全文保留元数据及访问限制。

题名初筛只分配下一步审查。context_review应说明为哪个已登记问题提供理论、测量、数据或验证用途线索；仅题名不能确定时保留uncertain。物种/病种不单独构成未登记的硬排除条件。暂定排除只表示题名未见相关线索；最终判断需相应摘要/全文证据。复核改变判断保留原decision/reason/screener；相似标题仅记录possible_same_study，不直接合并。首轮其他背景条目的标准仍需在摘要阶段统一检查。

## 来源和查询

1. PubMed：((histology[Title/Abstract] OR histopathology[Title/Abstract] OR "H&E"[Title/Abstract] OR "tissue image"[Title/Abstract]) AND ("spatial transcriptomics"[Title/Abstract] OR "spatial gene expression"[Title/Abstract]) AND (predict*[Title/Abstract] OR infer*[Title/Abstract] OR virtual[Title/Abstract] OR reconstruct*[Title/Abstract]))；另 2026 日期限制和简化宽查询。
2. Crossref/OpenAlex：histology spatial transcriptomics prediction；virtual spatial transcriptomics；histopathology gene expression；日期过滤和无日期追溯分开。明确记录接口排序、页数、总命中（只有接口返回时才填）。
3. arXiv：all:"spatial transcriptomics" AND (all:histology OR all:histopathology OR all:"H&E")；同义词补充和 2026 搜索。
4. bioRxiv：原站/API 和定向搜索均实际尝试；接口不可用记录错误，不能把搜索引擎发现说成完成数据库检索。
5. 期刊原站（Nature Methods 等）、会议官方库（NeurIPS/OpenReview、ICLR、ICML/PMLR、CVF、MICCAI/Springer）及官方作者代码库。
6. 每个高相关方法从参考文献后向追踪；前向用可访问引文索引/原站；版本用 DOI/arXiv/bioRxiv 标识及作者标题核对。

实际每次查询完整文本、时间、来源、接口/URL、过滤、返回记录数、总数/是否未知、分页范围、筛选及新增记录保留在日志。网页搜索仅记录工具可见结果条数，绝不当作数据库总命中数。

## 抽取与证据

每项：研究族 ID，标题、作者、年份、DOI/预印本标识、版本谱系及状态、来源 URL、阅读深度、任务/输入/输出/训练额外信息/部署额外信息、数据/患者切片/来源映射、切分、预训练重叠、预处理、指标/统计单位、对照公平、代码/权重/许可/复现、作者主张/原文支持/推断/独立实证、失败和未知。

缺失字段写 unknown/not_audited/not_applicable，不能用空白暗示已确认。阅读深度：metadata、abstract、full_text_partial、full_text、supplement、implementation；可多项并列，不因页面可访问而称全文已审计。

静态源码局部审查单列implementation_static_partial，扩展图/补充说明单列supplement_caption_partial；二者不能解释为已经运行实现或完整读取补充。历史读取受阻被新渠道解决时，更新当前限制并保留有日期的审计差量。

去重先标识精确匹配，再标题/作者人工核对；研究族与版本数分开。相关但不确定同族只连 possible_same_study 边，不静默合并。正式版和预印本重要结果差异单列。

缺陷证据等级：D0 搜索线索；D1 作者报告/原文观察但未独立核实；D2 多项独立研究报告（需查来源独立性）；D3 本项目在审计数据上独立重现。论文未报告、理论风险、可重现失败分栏。

## 缺漏、饱和与冻结

预定来源实际执行/受阻分开；高相关节点完成前后向追踪，连续两次有日期的增量轮次无新增任务/方法类别且新增关键方法少，才讨论冻结。记录每轮新增研究族、版本、类别及未获得资料；数量阈值只是覆盖诊断，不能证明穷尽。

本轮输出是 initial/open。主线决策、模型锁定、写作前增量更新；不创建自动监测。检索差量只在实质改变缺陷/机制/证据要求时触发路线重评。
