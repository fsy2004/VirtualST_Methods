# B02 证据更新：可比较条件与仍缺的实证

2026-09-18；阶段1继续，A1–A3冻结。项目[私有仓库](https://github.com/fsy2004/VirtualST_Methods)；本批没有选择主线、设计新网络或运行科学模型。

## 本轮真正改变了什么

**UTOPIA已有跨个体例，保证条件与可复现依赖需要分开审。** 已取得此前未读到的Methods：N1供训练/校准、N2 RNA掩蔽的例子存在；两者图像联合聚类前使用未公开内部批次校正。S16将组织簇内可交换性作为条件。不能将它概括成只在同样本使用，也不能将一个跨个体例扩展为任意患者迁移保证。其对象是阈值超过检验；STimage的NB/ensemble方差以及A3候选敏感性集合是不同对象。[UTOPIA原文](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12991153/fullTextXML)、[STimage原文](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12917206/fullTextXML)。

**基准代码提供了具体条件路径，也要求收缩笼统批评。** STP-Bench固定版本的默认面板准备未逐折筛选ID；特定数据模块的验证与测试使用同一dataset.ids条件；多checkpoint分支可按test PCC选优。同时，它支持case_id分组和外部复用训练面板，单checkpoint路径也不同。该commit晚于论文v1，尚无每个结果的配置映射。2025基准Methods默认最佳折规则、TCGA验证选fold例外、汇总代码跨折均值需逐任务对上；上游RDS未知，不能宣称所有图均受同一偏差影响。[固定源码审计与行号](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b02_benchmarks.md)。

**发现了一项实现层面的可反驳疑点。** 固定UTOPIA源码对并列分数用严格小于计数。设校准/测试真值均为0、预测均为0.5、null=0.05、1000个校准点且tolerance=0，则p值及BH后值均为1/1001，q=0.05时全部拒绝。主代理已回核源码和解析推演；未执行官方代码，未证明真实数据中存在该后果。XML公式方向还需对PDF核验。这不构成我们的新算法贡献，也不能据此宣称整套理论被推翻。[源码L23–39](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/conformal.py#L23)。

## 新增覆盖与数据可行性

- 新增FEAST、PixNet、CPNN、单细胞基础模型迁移、跨模态蒸馏5条会议登记线索。CVF等直接读取受限，只记元数据；GenST可访问页面不消除未来出版日期冲突。检索没有饱和。
- 登记总数53；其中18条做过正文局部审计、4条做过静态实现局部审计，二者重叠。原475条题名初筛不变，不能当全文纳入。
- HER2ST来源支持8患者/36切片；三组件远端声明总量377,407,834 bytes。B1单片摄取检查需5,518,772 bytes；每患者首片合计85,909,285 bytes。大小已做算术核验，具体获取版本/文件hash仍需补齐；没有下载数据。
- 10x相邻候选只有1供体；文件大小、与既有资源逐样本关系和预训练重叠仍未知。不能把它当干净最终确认集，也不能用它与HER2ST的差异直接归因平台。

来源、版本、许可与每片清单见[数据审计](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b02_data_feasibility.md)及[结构化manifest](https://github.com/fsy2004/VirtualST_Methods/blob/main/manifests/data_candidates_b02.json)。原始数据与权重未进入仓库。

## 验证与结论边界

B02实际11条关键词查询、52次直接读取，共63条操作；累计日志205条。总请求额度内以4个未用关键词配额换4次关键来源回核，过程记D009；未增加训练或下载原始数据的预算。独立静态复核收紧了3处表述；它不是独立科学复现。

本轮改善的是证据的具体性。尚未证明候选缺陷在本项目真实患者中成立，未量化偏差、泛化或校准收益。仅修评估流程或并列值处理，不足以证明具有本项目所要求的重大方法创新。

下一步优先补新增会议原文与版本、51条前向引文关系、源数据crosswalk及小型缺陷检查协议。主线选择仍依赖“真实失败—机制—最强竞品剩余缺口—最小否证”的完整链条；当前没有赢家，研究总目标不变。

[当前方案](https://github.com/fsy2004/VirtualST_Methods/blob/main/PLAN.md) · [候选与反证更新](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/candidates.md) · [不确定性原文/源码审计](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b02_uncertainty.md) · [会议差量及访问限制](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b02_conferences.md)
