# B03：关键原文闭合与首个真实数据入口

2026-09-18；阶段1继续，A1–A3冻结。完成了5项会议原文审计、51条既有前向索引的逐项核对、HER2ST–HEST来源对应，以及B1真实输入结构检查。没有训练预测模型，也没有确定研究主线。

## 真正改变研究判断的证据

| 观察 | 对研究设计的影响 | 仍不能声称 |
|---|---|---|
| HINGE的HER2ST测试片对应患者仍有其他片参与训练；CPNN明确患者级LOO | 区分未见切片和未见患者，按具体部署任务配对比较 | HINGE所有结论失效、CPNN无参考重叠，或全领域没有患者验证 |
| FEAST目标经过SPCS平滑；CPNN有scRNA/prototype监督 | 评估对象与额外监督分别登记，不能直接按PCC排行 | 仅凭平滑/参考使用就认定其方法无效 |
| MISO已有条件Poisson噪声界；DeepPathway已有特定缺氧/PIMO参照 | 信息限度、通路目标与正交验证已有竞争工作，需要明确剩余机制缺口 | 本项目“首次”提出这些主题，或其证据已覆盖任意患者/用途 |
| 51条前向索引含seed自身、3组版本关系 | 保留全部记录，单列50非seed及47暂定族组；7个原版本引用已确认 | 51篇独立前向论文，或该seed完整引用宇宙已搜尽 |

主来源：[HINGE Appendix A.2](https://arxiv.org/html/2603.19766v1#A1.SS2)、[CPNN §4.2](https://arxiv.org/html/2603.18461v1#S4.SS2)、[FEAST §4](https://arxiv.org/html/2603.25247v1#S4)、[MISO原文](https://www.nature.com/articles/s41467-025-66691-y)、[DeepPathway正式版](https://doi.org/10.1093/bioinformatics/btag643)。这些是原文/静态审计，不是本项目独立性能复现。

## 数据来源与G0实际输出

纠正上轮：`85df7411b987a7dec3feff9718b869a7a82091ec`是源commit，tree为`a7d6df2e392afde7357f2f9697b2748e95a3fb33`；B02历史保留，当前清单已纠正。[固定commit API](https://api.github.com/repos/almaan/her2st/git/commits/85df7411b987a7dec3feff9718b869a7a82091ec)。

HEST固定metadata将HER2ST的36切片逐一映射到SPA119–154，仍是同源8患者；B1=SPA148。因此它们不能作为两套独立验证队列。这也不证明某基础模型确实预训练过这些样本。[HEST固定metadata blob](https://api.github.com/repos/mahmoodlab/HEST/git/blobs/c4348a7787c030e403bebd73639892305b61970d)。

G0在注册清单后取得B1三组件，共5,518,772 bytes，低于8MiB上限。它们来自作者公开分析文件，不经过新账户/协议流程；GitHub组件的单独再分发许可仍未知，原数据仅保留本地并被Git忽略，没有把Zenodo CC自动移用。

| 实际检查 | 结果 |
|---|---|
| 计数矩阵 | 295 spots × 15,109 genes；计数有限、非负、整数 |
| spot/坐标 | 295个ID唯一、全部匹配，无取整碰撞或重复像素中心 |
| 图像 | 9260 × 9912，RGB JPEG，完整解码；全部坐标在图内 |
| 来源完整性 | 三文件bytes/Git blob/SHA-256与固定清单及receipt一致 |
| 特殊输入 | 457个全零基因、0个零library spot；保留记录，未做删基因/归一化 |
| 独立复核 | 另一代理未调用主审计函数，用pandas/PIL/hashlib完成23项检查，全部通过 |

Pillow触发默认大图像像素warning，已原样保留；未修改安全阈值，完整解码成功。坐标在图内、ID匹配和双人结构核对**不证明组织配准正确、生物真实性或方法有效性**。

实际输出见[运行结果](https://github.com/fsy2004/VirtualST_Methods/blob/main/experiments/B03_G0_B1/contract_result.json)、[独立检查](https://github.com/fsy2004/VirtualST_Methods/blob/main/outputs/b03_data_independent_check.json)。注册清单、运行时间、代码/协议hash及原协议快照同目录可追溯。原始输入不在GitHub。

## 协议与验证

G1的8患者开发诊断草案已补齐MAE中位数常数基线、患者等权ridge目标、空间局部对比定义及整向量置换。它仍缺图像描述符、物理尺度和实际运行预算，状态为**未运行且尚未完全冻结**。单片G0不会替代患者外验证，也不会使N1自动胜出。[当前协议](https://github.com/fsy2004/VirtualST_Methods/blob/main/protocols/development_defect_check.md)。

摄取器先以失败测试确认精确整数/重复像素缺口，再修复；最终11项摄取测试与8项元数据测试通过。旧28文件/3核心hash、51源记录绑定和3原始组件hash校验通过。测试支持计算行为与证据保存，不支持科学模型有效性。

登记现为61条，29条局部正文、5条局部静态实现（重叠）；新增8项登记都来自已有发现队列，不是8篇新发现。B03共8关键词、53直接读取（含3数据读取）；累计266操作，文献搜索仍未饱和。EPS正文、会议终版差量、参考逐折隔离与编码器预训练重叠仍待查。

下一步：图像-坐标视觉核对，完成八患者首片固定清单与尺度审计，冻结G1的剩余规则和资源预算再做患者级开发诊断；同时补CPNN参考边界、MISO条件及EPS全文。最终主线依旧由用户在具体证据比较后决定，当前没有赢家。

[当前方案](https://github.com/fsy2004/VirtualST_Methods/blob/main/PLAN.md) · [候选更新](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/candidates.md) · [会议原文审计](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b03_conferences.md) · [前向引文审计](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b03_citations.md) · [来源对应](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b03_data_provenance.md)
