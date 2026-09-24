# B02 基准审计：独立静态反证检查

日期：2026-09-18。审查者：journal_requirements。对象：`literature/b02_benchmarks.md` 与本地固定版本缓存。未新增网络读取，未安装、导入或执行第三方代码。通过 XML 解析读取 PMC11814321 的有关段落；本次不是论文结果独立复现，也不量化偏差。

## 需要补充或收紧的具体表述

1. **2025 论文存在更明确的任务条件，建议补入，避免默认规则被跨任务传播。** XML 的 Methods → `Gene expression prediction` 确实写出每折验证集选 epoch，再默认以测试表现选择四折中的最佳模型，并保留“unless specified otherwise”例外。另一方面 Results → `Comparing the translational potential across methods using TCGA-BRCA data` 明确将该 TCGA 分析使用的 best-fold 模型描述为依据 validation set performance 选取。主文审计已用“默认”限制，但未列这一直接例外。建议增补：TCGA 段落另声称基于验证表现选 best fold；需逐分析核对，不能把 Methods 默认测试选优规则自动用于所有 TCGA/外部结果。原文之间的具体对应仍未闭合，不能自行断定哪段实际执行。

2. **“文稿—汇总代码不一致”略强，宜改为“表述与汇总路径尚未闭合”。** Rmd L398–406、468–476、538–546 明确先保留 `train_fold` 汇总，再去掉该分组求均值，支持“可对输入中存在的多个 fold 汇总”。但若上游 RDS 只保留最佳 fold，第二步可能不形成实质跨折平均。审计正文已正确保留此条件，最后“文稿—汇总代码不一致/上游不可见”的概括应沿用同等强度。建议保留“存在反对所有指标仅取最佳折这一概括的代码线索”，不要升级为已证实文稿与实际执行矛盾。

3. **STP 相同 ID 结论基本有支持，建议补齐对象级边界。** `base_datamodule.py` L39–44 在 fit 与 test 均实例化 `phase='test'`；`base_dataset.py` L114–123、260–276 在非 inference、同一 metadata 内容、相同非空 fold、未设 `ref_data_dir` 时获得同一 `ids` 列表。若 fold 为 None，则 `_get_ids` 返回整份 ID 而非按 `fold=test` 筛选，虽然两次仍可相同。建议明确上述结论是 **dataset.ids 层级**；`base_datamodule.py` L50–57 将实际 loader 交给 policy，本次未读 policy 实现，尚不能由 IDs 列表相同单独证明两 loader 实际遍历的全部 spot/采样权重一致。审计现有“限定 BaseDataModule+STDataset 路径，不能映射全部模型”的边界正确，无需撤回 ID 层级观察。

## 未发现需要撤回的重点判断

- **多 checkpoint 的 test 选优有直接源码依据，现文没有不当泛化为所有模型。** `train_utils.py` L463–509 仅在候选数大于 1 时按 `trainer.test` 返回的 `test_PearsonCorrCoef` 更新最佳结果，并按 patience 停止继续遍历；L515–524 的单 checkpoint 路径没有该额外选择。L276–295 的 `mode='max'` 使用 `save_top_k=1, save_last=False`，已被正文作为反证边界保留。补充实现细节：L419–429 的候选收集会将 `last.ckpt` 追加回列表，因此是否进入多 checkpoint 分支要看实际目录，不能只看 `save_top_k`；现文“通常只保留1项”的措辞适当。
- 没有实际运行配置、日志、checkpoint 清单与论文图表的映射，现有源码只能确认条件路径，不能证明每项发表结果使用它，更不能估计排名变化或乐观幅度。主文已明确此限制。
- 2025 文稿对同患者相邻切片同折、每轮训练/验证/测试分开及验证选 epoch 的说明，与默认 best-fold 规则应并列记录。主文已经保留这些反证信息。

## 审查边界

本次重点读取两仓库上述相关函数、Rmd 对应汇总块和论文两个相关段落；未追踪所有类继承、loader policy、训练入口、预计算 RDS、历史结果 commit、补充材料或全部下游分析。审查发现的是两处建议收紧及一处边界补充，不构成运行级缺陷确认。未改动主审计文件。

## 主代理处理

采纳3项：已回读TCGA段落并补验证集选fold例外；将文稿与汇总路径描述为尚未闭合；将STP结论限定dataset.ids和已核配置路径，并明确loader policy未读。未执行第三方代码，未估计偏差。
