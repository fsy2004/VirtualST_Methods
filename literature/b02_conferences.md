# B02 官方会议来源增量审计

日期/截止：2026-09-18；状态：开放，访问受限。服务 PLAN B02 的会议补查与版本核验；不选主线、不训练。预算使用：8 条关键词查询、12 次直接官方网页/API读取，均保留在 search_b02_conferences.jsonl。两组查询各返回 15 条可见结果（包括跨年/邻近主题及重复页面）；无法把结果精确分配到组内每条查询，故逐查询数为 unknown，数据库总命中未知。查询均显式传 domains 并使用正确 site:。2026 是检索词，不等于数据库日期过滤；截止日另行解释。

## 本轮可用结论

1. 首版登记仍有可补的官方会议线索，不能依据已有 48 条记录或本轮访问受限认定饱和。
2. 为整合准备 6 条建议：5 条新登记候选（其中跨模态蒸馏已在题名队列出现），1 条 GenST 版本证据更新。直接取到正文或补充的新增方法为 0；新 CVPR 条目仅保留官方索引元数据和任务线索，不提取性能为确定证据。
3. GenST 的问题已定位为“目前页面可见性、未来 bibliographic date 和早期版本日期”三个不同字段，尚未解决出版日期冲突。

## 来源覆盖与限制

| 预定来源 | 本轮执行 | 实际所得 | 仍缺 |
|---|---|---|---|
| NeurIPS/OpenReview | Q01/Q07；NeurIPS 2026 dates页面 | 本轮组合结果没有可归属的新增NeurIPS2026核心条目；日期页超时 | 不能据此说无相关研究；未遍历全部submission/accepted list |
| ICLR/OpenReview | Q02/Q08；既有HistoPrism forum及公开API | forum出现浏览器验证；API 403 | 本轮未独立再确认HistoPrism状态；未完成ICLR全部目录筛选 |
| ICML/PMLR | Q03含PMLR/ICML域；ICML2026 papers页 | PMLR返回MICCAI workshop条目；ICML页面仅JS壳 | Q03不是ICML专属目录检索；ICML论文列表未实际取得 |
| CVPR/CVF | Q04；4个候选官方HTML | 官方索引有2026 BibTeX/页码/作者；4个直接打开均403 | 正文、supp、官方代码/许可、版本与患者划分未审计 |
| MICCAI | Q05；2026官方论文目录；PMLR workshop | 2026目录不可访问；检索返回2025/2024邻近方法；PMLR GenST直接可读 | 不能把2025返回结果当2026覆盖；主会及workshop未完整遍历 |

访问限制未以登录、验证码或其他方式绕过。未下载原始数据、权重或论文文件；没有运行作者代码。新增本地文件仅本审计、日志及候选JSON，无论文全文缓存。

## 6 条有界登记建议

具体完整schema在 work/b02_conference_candidates.json。unknown 表示本轮未审计；不能用题名推定部署条件。

| 条目 | 当前身份/来源 | 相对既有登记 | 任务及核验边界 |
|---|---|---|---|
| FEAST | [CVF官方索引页](https://openaccess.thecvf.com/content/CVPR2026/html/Jeong_FEAST_Fully_Connected_Expressive_Attention_for_Spatial_Transcriptomics_CVPR_2026_paper.html)，CVPR2026 pp26793–26802 | 既有studies未见此题名 | 图像到空间表达候选；图上下文/负注意力机制须正文证据，不把可视化注意力直接当生物作用 |
| PixNet / From Spots to Pixels | [CVF官方索引页](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_From_Spots_to_Pixels_Dense_Spatial_Gene_Expression_Prediction_from_CVPR_2026_paper.html)，pp19791–19800 | 既有studies未见此题名 | 密集表达预测候选；spot聚合有效不自动证明像素/细胞分辨率有效 |
| CPNN | [CVF官方索引页](https://openaccess.thecvf.com/content/CVPR2026/html/Nishimura_Cell-Type_Prototype-Informed_Neural_Network_for_Gene_Expression_Estimation_from_Pathology_CVPR_2026_paper.html)，pp19801–19811 | 既有studies未见此题名 | 细胞类型prototype相关竞品；参考来源、组成权重含义和spot/slide任务需分开 |
| Adapting a Pre-trained Single-Cell Foundation Model… | [CVF官方索引页](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_Adapting_a_Pre-trained_Single-Cell_Foundation_Model_to_Spatial_Gene_Expression_CVPR_2026_paper.html)，pp5720–5729 | 既有studies未见此题名 | 基础模型迁移/条件生成线索；新增监督与先验预算、预训练重叠未知 |
| Cross-Modal Knowledge Distillation… | [CVPRW/CVMI官方索引页](https://openaccess.thecvf.com/content/CVPR2026W/CVMI/html/Hizmi_Cross-Modal_Knowledge_Distillation_from_Spatial_Transcriptomics_to_Histology_CVPRW_2026_paper.html)，workshop pp6505–6514 | 题名队列META0357/0360已存在；非完全新发现 | 索引摘要指向niche结构蒸馏，不能混记为基因表达定量预测；arXiv2604.09076版本关联待作者/正文核对 |
| GenST | [PMLR v316/wood26a](https://proceedings.mlr.press/v316/wood26a.html) | 已登记genst_wood，仅更新版本证据 | 官方页面直接读取成功；仍保留未来日期/早期版本未知，不重复计新研究族 |

四个新增CVPR题名未在本次读到的48条studies登记出现，定向搜索532条queue也未命中对应题名；这只支持当前文件差量，不等于完成跨名称/预印本语义去重。CVF正文直读失败，因此出版状态标为 official_proceedings_metadata_indexed_direct_page_blocked，区别于完成正文核验。这里列出的机制风险是本项目后续核查问题，不能据此称方法已存在失败。

## GenST 日期与版本

[PMLR页面](https://proceedings.mlr.press/v316/wood26a.html)显示 Wood、Hu、Rittscher、Li 四作者；BibTeX 为 2026、27 Sep，footer为05 Jul 2026编译。页面在本次截止日前确实可读取，所以该工作可作为截至日公开可见线索登记；不能把9月27日当作已经发生的出版事件。

精确题名检索定位 [OpenReview PDF id=LHVSSaCKL6](https://openreview.net/pdf?id=LHVSSaCKL6) 及已有哈希PDF线索；搜索引擎“1.1 years ago/11 months ago”不是可引用的版本发布日期。forum验证页与API403使原始posting date/decision未取得。不能据标题和相同作者直接声称两个PDF逐字相同；新旧结果/面板/样本规模差异仍待版本比较。

## 已发现但本批未深入的邻近/追溯线索

- CVPR2026 MHAL（空间域聚类）、BRGMAR（bulk/ST/病理联合异常区域检测）、WACV2026 SENCA-st（区域识别）：目标不同，暂为背景线索。
- PMLR v316 MVHybrid 与 From Gene Expression to Tissue Morphology 同样显示27 Sep的将来日期；保留为日期待审条目，未计已确认截至日正式发表。
- MICCAI2025 HISTEX、HAGE、PEKA、跨切片插值与zero-shot方法、2024 completion基准：官方定向结果提供回溯入口，但没有以2026新方法入本批6条登记。主代理可在后续有界批次按问题相关性补读。

本批未足以确认新增“任务类别”；出现多个未深读方法已经说明不能以低增量作饱和论据。下一步应先获得候选原文/补充与版本元数据，再审其患者/来源、训练独占处理和输入预算。没有证据支持主线优胜或淘汰旧A1–A3。
