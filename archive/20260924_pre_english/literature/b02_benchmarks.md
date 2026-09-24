# B02：基准实现与论文描述的对应审计

日期：2026-09-18。对应H-B02-2；仅静态阅读，未安装、导入或执行第三方代码，未量化任何偏差。源码仅保留于被Git忽略的work/b02_benchmarks；本文件为原创审计摘要。完整访问、响应hash见search_b02_benchmarks.jsonl。基准部分14次直接读取、0次关键词搜索（D009额度替换），其中2次网页、4次GitHub元数据和8个源码文件；同日志B15/B16另记主代理UTOPIA回核。预处理工具文件读后发现不是基因选择调用入口，后续改查实际API调用。

## 固定版本

| 研究 | 本次固定版本 | 与论文关系 |
|---|---|---|
| STP-Bench | [dd476415a2dd86800ea27ab02d5b6ff88a37d178](https://github.com/NEXGEM/STP-Bench/tree/dd476415a2dd86800ea27ab02d5b6ff88a37d178)，commit 2026-09-10 | 比2026-09-05 arXiv v1晚5日；未取得论文结果与具体运行commit的一一映射，不能把当前分支的所有路径认作论文实际执行 |
| HEtoSGEBench | [4706dc8e8e8b7cb2387eb32929d8b79d289deac3](https://github.com/SydneyBioX/HEtoSGEBench/tree/4706dc8e8e8b7cb2387eb32929d8b79d289deac3)，commit 2025-02-05 | 本次仓库为分析Rmd及工具；读取的是结果汇总层，不是全部模型训练入口。Rmd头部声明Apache-2.0，未复用代码 |

## STP-Bench：确认的条件路径及反证边界

| 观察 | 不可变源码锚点 | 可以支持的结论 | 不能支持/反证路径 |
|---|---|---|---|
| 基因选择读取ids.csv全部sample_id，无fold过滤；HMHVG汇总这些样本 | [get_geneset.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/preprocess/get_geneset.py#L13)，L13–26、48–95 | 指定ids.csv包含哪些样本决定面板信息边界，选择函数本身不会隔离训练折 | 若调用者提供独立训练专用ID，则该函数可用于训练独占选择；不能仅因求并集就认定所有运行泄漏 |
| API默认按同一metadata目录准备基因，再生成切分 | [data_pipeline.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/api/data_pipeline.py#L206)，L206–246、549–556 | 当执行prepare_genesets且未预置面板时，默认流程未做逐折重选。即使已有fold列，load_data仍不按列筛选 | 已有面板且overwrite=False会跳过；需取得具体论文运行配置及面板来源，才能映射到每项结果 |
| fit验证与test均用phase=test | [base_datamodule.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/core/base_datamodule.py#L31)，L31–44；[base_dataset.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/dataset/base_dataset.py#L114)，L114–123、260–276 | 在BaseDataModule+STDataset、非inference、相同data_config/非空fold及metadata内容且ref_data_dir未设的路径，两者dataset.ids由同一fold=test条件确定。此路径未分出独立内层验证ID | loader交给policy，尚未核查实际spot采样/权重，ID相同不证明实际遍历完全相同。自定义数据类/配置、外部数据或历史版本可不同；未运行 |
| 训练回调监控val_target；多checkpoint评估可再按test PCC选优并提前停止遍历 | [train_utils.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/core/utils/train_utils.py#L265)，L265–317、323–360、444–515 | 独立内层验证不能只看变量名。len(ckpt_paths)>1时源码明确按trainer.test结果选优；单checkpoint分支不执行该额外选择 | mode=max的回调通常只保留1项；不能写所有模型均经过test多checkpoint选优，更不能估计乐观幅度 |
| 支持病例分组，并非一律随机切片 | [split_data.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/preprocess/split_data.py#L8)，L8–25 | 有case_id时用GroupKFold；没有时退回KFold；已有完整fold列直接保留 | case_id是否等于真实源患者、缺失值与预设切分是否可靠尚未审计。该支持证据反对“一律未按患者划分”的概括 |
| 外部评估支持复用训练面板 | [base_dataset.py](https://github.com/NEXGEM/STP-Bench/blob/dd476415a2dd86800ea27ab02d5b6ff88a37d178/src/dataset/base_dataset.py#L223)，L223–258 | ref_data_dir优先，genes_override另有显式入口 | 不能因内部面板边界问题就宣称外部评估必定用目标RNA选面板；实际参数仍需审计 |

新问题是“在同一表示/信息预算下，严格训练边界是否改变结论”，尚不是已确立的方法学贡献。STP-Bench对表示混淆的作者层面证据仍有参考价值，不能因这些条件路径否定全部结果。

## HEtoSGEBench：保留文稿与汇总代码之间的未闭合处

- [论文Methods公开全文](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11814321/fullTextXML)明确描述：同患者相邻切片同折；每轮训练/验证/测试分开；每折checkpoint由验证PCC选择。另写默认报告基于测试表现选出的四折中最佳模型。应同时记录这些支持与限制，不能只摘后一条。
- 同文Results的TCGA-BRCA段落另明确称该任务best-fold模型依据验证集表现选择。主代理已回核这一任务例外；不能把Methods的默认测试选优规则自动套给所有TCGA/外部结果。
- [02-BenchmarkPredictedExprs.Rmd](https://github.com/SydneyBioX/HEtoSGEBench/blob/4706dc8e8e8b7cb2387eb32929d8b79d289deac3/benchmark%20pipeline/02-BenchmarkPredictedExprs.Rmd#L89) L96–116、168–182读入预计算RDS/CSV，并在整张processed_expr表上取HVG，没有此处的训练折过滤。此HVG用于结果子集分析；不能直接当作已证实改变训练目标面板的代码证据。
- 同文件L394–411等汇总代码先按train_fold，再跨fold求均值；这给“所有最终指标均只用最好一折”的概括提供了必须解释的反证。RDS内包含哪些折、是否已在上游筛选尚未取得，当前无法闭合到每张论文图。保留文稿默认规则的观察，但不把它冒充代码级重现。
- 论文HSG规则使用训练与测试集稀疏度，属事后/适应性子集与预定目标面板需要分开的审计问题。其数值后果、训练原入口与所有补充分析仍未知。

## 对本项目的直接约束与最小后续检查

1. 面板学习、checkpoint选择和候选筛选均纳入相应训练/内层边界；外层数据仅评分。将验证集变量改名不能修复信息路径。
2. 首个真实开发实验应保存每一阶段访问的患者/切片ID、面板hash与拟合来源；先做固定表示的线性/简单非线性对照。是否重现上述基准的具体设置取决于数据与运行材料可得性，不能先承诺影响大小。
3. 保留两种待核方向：本文档中确切条件路径，以及文稿表述与汇总路径尚未闭合/上游不可见。下一步取运行配置可以推翻或缩小当前判断；不需要新架构来解释全部差异。

证据等级为D1原文/静态实现观察，未升为D2独立队列或D3独立实证。阶段2主线尚未选定。

独立静态复核：journal_requirements对源码/原文反证检查后，补充了TCGA任务例外、收紧dataset.ids边界、将“表述不一致”改成“尚未闭合”。完整处理记录见outputs/b02_independent_review.md。代理复核不是独立运行。
