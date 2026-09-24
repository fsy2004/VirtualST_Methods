# B03：2025基准的前向引文筛查与谱系审计

执行日：2026-09-18；输入为首版已保存的`work/metadata/API-EPMC-FWD.json`，seed为MED/39934114。逐条结果见`citation_screen_b03.jsonl`，访问及失败见`search_b03_citations.jsonl`。本批没有重新拉取前向列表，因而51是既有快照的记录数，不是截至今日完整引文数。

## 实际范围与计数

保留全部51个source+ID及原题名：22条待全文纳入判断、25条背景/综述、2条摘要层面暂定范围外、1条不确定、1条seed本身。2条范围外分别为GWAS转化综述和以生物序列为输入的UNICORN；没有删除原队列判断。

- 前向索引含seed自身，原因未确定；扣除后是50个索引记录，不能写成51篇真实前向论文。
- 发现3组列表内预印本—正式版关系：VRI、SpatialEx、视觉ST综述。按这3组关系归并后是47个暂定研究族组；其余族关系未完全审计，47不是最终独立证据数。
- 47/51可经本批精确标识补齐后关联原队列，另4条仅有题名匹配；所有51条在原队列已有标识或题名线索。因此本批新增外部发现题名为0，但它显著提高了已有条目的读取深度和去重质量。
- 7条可精确关联现有`studies.jsonl`。未登记不等于未发现；不能把新增人工登记数量当新增文献检索收益。
- 6篇XML中核见seed参考文献，另1篇SpatialEx期刊预览的参考表确认，共7条原记录的引用关系已确认。DeepPathway正式版也核见seed，但51列表含的是旧预印本，故另记1条后续版本确认，不能替代旧版引用核实。
- 完成14次直接读取、0条关键词查询；7篇全文XML取得并局部审读，另有摘要/版本/参考表阅读。EPS正文网页不可访问，源XML HTTP429；SpatialEx Methods为订阅内容，未取得。没有运行第三方代码或下载数据、权重。

## 版本关系及日期

| 研究族 | 列表中的记录/标识 | 可支持关系与限制 |
|---|---|---|
| VRI | MED/40803647：10.1016/j.modpat.2025.100866；PPR1008124：10.1101/2025.04.22.25326170 | PubMed正式版Update of包含旧DOI；PPR连接另注明title-first-author匹配。主要摘要数值一致，尚未比较全部结果/补充材料。 |
| SpatialEx | MED/41407925：10.1038/s41592-025-02926-6；PPR984010：10.1101/2025.02.23.639721 | Europe PMC双向CrossRef preprint关系；原站在线日期2025-12-17，卷期为2026。不能仅按pubYear说首次公开于2026。 |
| 视觉ST综述 | MED/42184118：10.1093/bib/bbag255；PPR1102267：10.1101/2025.10.13.682148 | 正式版PubMed Update of给出精确旧DOI和MED/41280008；题名变化保留。 |
| DeepPathway | 列表PPR1056189：10.1101/2025.07.21.665956；后续MED/42647188：10.1093/bioinformatics/btag643 | 双向索引title-first-author连接，正式版首发2026-08-26，原队列已有META0005。正式版摘要扩为多癌数据；完整版本变更未比较，不双算独立方法。 |

其余provider链接逐条保留在JSONL，尤其CPS、MISO、STimage、GHIST、Path2Omics、SpatialFinder；未读取连接目标的条目只作为后续线索。相同“MISO”缩写不足以合并：本批Schmauch等的H&E预测MISO（10.1038/s41467-025-66691-y）不同于SpatialEx参考表中的Coleman等空间多组学整合MISO。

## 优先正文审计：信息边界与反证

以下均为作者报告或原文所述流程；没有本项目独立性能复现。XML是正文来源，不代表补充资料或完整实现已审计。

| 方法/原文锚点 | 本批确认 | 比较所需边界/未知 |
|---|---|---|
| [DFCE-KanT](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13499228/fullTextXML)，§2.1、§2.2.3、§3.1、§3.3；seed ref `btag502-B43` | H&E—表达/坐标对比学习，推理从已知表达库KNN检索；HER2+作者用32片/7患者，cSCC12片/4患者，LOOCV留一切片。§3.3另按新方法选出的top10基因比较可视化。 | 同患者多片LOOCV不能支持患者完全独立；§2.1每片HVG与训练片表达率过滤分别报告，需代码确认最终面板。K选择、检索库边界和预训练污染未核。top10子分析不能替代全预定面板结论。 |
| [CPS](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13340176/fullTextXML)，§2.2–2.6、§3.1、结论；seed ref `btag218-B11` | ST表达/邻接训练教师，蒸馏到坐标学生，估计补全、去噪及连续重建；结论明确不依赖辅助组织图像。 | 不能作为同信息预算的H&E-only新患者预测基线。超分辨的空间平滑指标及H&E视觉符合不等于独立分子金标准；遮蔽细则在未读补充资料。 |
| [HiST](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12955878/fullTextXML)，`advs73517-sec-0050`、`sec-0140`、`sec-0210`；seed ref `advs73517-bib-0028` | 目标基因Moran's I在每癌种所有样本计算，并按跨样本中位数选择；结果用样本LOOCV。另明确有BRCA训练→HER2跨队列例，不能说完全没有外部验证。 | 全样本目标选择是原文流程；它对泛化估计的数值影响未测。LOOCV的源患者映射、源码实现、附录表未审。TCGA生存任务与spot表达任务的证据单位不同。 |
| [MISO—Schmauch等](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12748640/fullTextXML)，Methods `Sec12`、`Sec15`、`Sec17`、`Sec19`、`Sec28`；seed `CR40` | PETACC8训练48位不同患者，另24样本在开发后取得；作者有HEST跨域和HER2ST匹配原基准划分。噪声模型给出Poisson混合下相关上界；H0-mini预训练来源含TCGA。 | MOSAIC Methods写348样本/328患者，Discussion笼统说不同患者，不能用348当独立患者。MOSAIC五折是否患者分组待代码；跨平台/患者污染未审。TCGA下游应用与编码器预训练可能重合，不能写全无重叠。 |
| [BiSCALE](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13159098/fullTextXML)，§4.1、4.2.1、4.4；seed `advs74561-bib-0025` | 同时使用bulk与spot监督；作者写患者级五折、训练内部10%验证及额外保留HTAN样本。基因按图像特征—表达相关性联合排序选1000。 | Methods的选择段未明说每内层训练边界重拟合，不能据此断言真实泄漏；应核代码。监督和预训练资源须配平，bulk外部CPTAC不能当独立spot外部队列。 |
| [DeepPathway正式版](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13585171/fullTextXML)，§2.3–2.5、§3.2、§3.4；seed `btag643-B41` | 直接预测UCell通路分数；大前列腺数据两患者，分别比较混合切片与患者留出；有不同研究来源的ST示例。GBM的相邻切片PIMO染色构成特定缺氧用途的正交参照。 | 两患者不能支持广泛人群推断。UCell Rmax按全部样本spot取中位数的流程需划分审计；通路不是基因表达等价目标。正文PIMO主要为视觉符合，未读补充图不能宣称盲法量化已完成。 |

MISO的`Rmax=sqrt(1-mean/variance)`来自条件Poisson计数模型和能访问潜在强度的oracle；原文承认强度可含技术效应。它不是“图像包含多少生物信息”的无条件上界，也不能把高Rmax等同于形态可辨识。抽样估计、过度离散和技术混杂需另审。EPS摘要则直接以图像—表达互信息定义可预测分数；其[官方版本接口](https://api.biorxiv.org/details/biorxiv/10.1101/2025.11.04.686651)返回2025-11-05 v1，正文未取得。二者使“预测难度/信息上限尚无人处理”成为不受支持的表述，但不自动淘汰改善这些问题的候选。

[SpatialEx期刊页](https://www.nature.com/articles/s41592-025-02926-6)支持单细胞表达预测和跨切片多组学整合的对象区别，并可确认参考文献34指向seed；Methods不可访问。这里没有把摘要的百万细胞规模换算成独立患者证据。

## 对当前计划的影响

1. 保留预测、参考驱动重建、坐标补全、跨尺度表达、通路/组成签名及蛋白预测的分别比较。CPS、Image2Count、SpatialEx等可提供思想，但不是同一部署输入下可直接排序的竞品。
2. 泛化/目标选择仍值得做真实数据诊断；同时必须保留MISO、BiSCALE、HiST、DeepPathway已报告的患者或外部验证反证，不能笼统称全领域没有这些设计。
3. 组成/状态、信息限度与噪声分解候选须比较EPS、MISO噪声界、通路目标和现有独立用途证据；没有形成获胜主线，也没有证明新方法贡献。
4. 本批闭合的是单个seed的既有列表初筛与局部原文核对。其余43个非seed记录的原版本引用尚未逐项确认（其中DeepPathway后续版已确认）；其他seed的前向和各关键节点后向追踪仍未完成。零新题名来自复用旧列表，不是检索饱和证据。

## 保留与复核

原51条原题名、source+ID和快照SHA-256绑定保留；每项补充DOI、精确ID/仅题名的两类关联、出处日期、provider谱系关系及原版本引用状态。原文响应仅在`work/b03_citations/`，不入Git；审计锚点与逐条记录可入Git。没有改写原`screening_queue.jsonl`或`studies.jsonl`。
