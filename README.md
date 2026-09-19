# VirtualST_Methods

目标：从 H&E/组织病理图像预测空间基因表达，以 spot 级任务为核心，研究具有实质方法学意义的新算法或重大改进。Nature Methods 是研究设计质量参照，不是已取得的成果等级。

当前：2026-09-19，用户已选N1与N3并行深入；B04完成首轮理论迁移、直接对照、假设账本与方法范式草案，进入阶段4最小规范准备。当前交付见 `outputs/B04_THEORY_TO_METHOD.md`。未新增第三条独立路线，A2为有条件储备。阶段1覆盖缺口仍开放；已有B1结构审计，没有模型性能、方法有效性或新颖性结论。最新计数/限制见 STATE.md 和 manifests/。

接续顺序：遵循 `AGENTS.md`，压缩/新会话/交接后先完整读 `USER_RESEARCH_PROMPT.md`、`PLAN.md`、`STATE.md`，再读相关 `DECISIONS.md`、协议和证据。原始 prompt 已逐字保存并登记 SHA-256；后续用户修订进入决策记录，不静默重写原文。唯一当前总方案是 `PLAN.md`。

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

build_registry 从保留的 literature/extractions、metadata_candidates、title_screening 构建统一登记与队列；只合并确定标识，不按标题/方法简称强并。verify_project 检查旧文件保存、来源哈希和记录结构；它需要本地旧材料及 work/metadata 缓存，克隆仓库本身不包含这些原文响应。测试验证记录身份与输入契约行为，未验证科研算法有效性。

`build_registry.py` 默认保留已登记检索截止日；有真实增量后用 `--as-of YYYY-MM-DD` 显式推进，不因重建时间自动宣称检索更新。`verify_project.py` 同时核原始prompt字节/字符数与SHA-256。

src/search_metadata.py 是首轮有界接口脚本，遇已有日志会拒绝覆盖。后续检索应新建带日期的运行/日志并登记差量，不能清空旧文件后假装新结果。完整查询URL保存在search日志，动态接口重放不保证返回同一历史快照。


B03数据入口：`manifests/data_candidates_b03.json`为当前固定来源/HEST对应表（纠正B02的commit/tree误标）；`manifests/her2st_b1_acquisition.json`与`experiments/B03_G0_B1/`保存注册、hash、实际结果和协议快照。`src/audit_data_contract.py`只读检查输入，拒绝覆盖已有输出。数据在被忽略的`data/`目录，克隆仓库不会得到原数据；本地读取不等于再分发许可。`protocols/development_defect_check.md` 的G1保留为未运行的候选工具，已撤销默认接续地位；主线选择后再判断其是否服务具体否证。
