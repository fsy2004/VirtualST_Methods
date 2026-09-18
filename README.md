# VirtualST_Methods

目标：从 H&E/组织病理图像预测空间基因表达，以 spot 级任务为核心，研究具有实质方法学意义的新算法或重大改进。Nature Methods 是研究设计质量参照，不是已取得的成果等级。

当前：阶段 0 已完成；阶段 1 已整合B03证据与数据契约审计（2026-09-18），检索仍开放。已读取B1真实输入并核验结构契约；尚无选定主线、模型性能、方法有效性或新颖性结论。最新计数/限制见 STATE.md 和 manifests/；本批交付见outputs/B03_EVIDENCE_AND_DATA.md。

接续顺序：先读 `PLAN.md`、`STATE.md`、`DECISIONS.md`，再读当前协议和实际证据。唯一当前总方案是 `PLAN.md`。

旧 A1–A3 保持原位冻结；本项目仅登记身份和文件校验值，不沿用旧执行队列。新旧结果不得混用。

常用入口：`protocols/search_protocol.md`（检索）、`literature/search_coverage.md`（覆盖与缺漏）、`literature/evidence_map.md`（任务/证据图谱）、`literature/candidates.md`（候选）、`literature/nature_methods_requirements.md`（期刊要求）、`outputs/`（审查材料）。实验目录随真实工作产生，不预建空实验。

GitHub：[fsy2004/VirtualST_Methods](https://github.com/fsy2004/VirtualST_Methods)，创建时已验证私有；每次同步再次核验。原始数据、论文全文、模型权重、凭据及临时缓存不得入库。当前私有协作不等于论文所需公开复现已完成；公开发布另需授权。

## 可复核入口

```powershell
Set-Location 'C:\Users\fsy\Desktop\VirtualST_Methods'
python src/build_registry.py
python -m unittest discover -s tests -v
python src/verify_project.py
```

build_registry 从保留的 literature/extractions、metadata_candidates、title_screening 构建统一登记与队列；只合并确定标识，不按标题/方法简称强并。verify_project 检查旧文件保存、来源哈希和记录结构；它需要本地旧材料及 work/metadata 缓存，克隆仓库本身不包含这些原文响应。测试仅验证文献记录行为，未验证任何科研算法。

src/search_metadata.py 是首轮有界接口脚本，遇已有日志会拒绝覆盖。后续检索应新建带日期的运行/日志并登记差量，不能清空旧文件后假装新结果。完整查询URL保存在search日志，动态接口重放不保证返回同一历史快照。


B03数据入口：`manifests/data_candidates_b03.json`为当前固定来源/HEST对应表（纠正B02的commit/tree误标）；`manifests/her2st_b1_acquisition.json`与`experiments/B03_G0_B1/`保存注册、hash、实际结果和协议快照。`src/audit_data_contract.py`只读检查输入，拒绝覆盖已有输出。数据在被忽略的`data/`目录，克隆仓库不会得到原数据；本地读取不等于再分发许可。下一阶段协议在`protocols/development_defect_check.md`，G1未运行。
