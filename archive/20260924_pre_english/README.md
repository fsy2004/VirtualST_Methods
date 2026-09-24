# VirtualST_Methods

目标：从 H&E/组织病理图像预测空间基因表达，以 spot 级任务为核心，研究具有实质方法学意义的新算法或重大改进。Nature Methods 是研究设计质量参照，不是已取得的成果等级。

当前：2026-09-23，N3主线与全部原始研究目标保持。B10受限标量共同成本求解器完成，6项新行为检查及四个oracle对照通过；99报告双方52/99且候选更慢，尚无方法优势或真实患者验证。见[本轮结果](outputs/B10_RESULTS.md)、[机制门槛](outputs/B10_MECHANISM_GATE.md)及[本机资源](outputs/B10_LOCAL_RESOURCE_GATE.md)。下一步闭合真实开发输入与完整查询几何；N1备用，A1–A3冻结。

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


B05行为重放：`python src/run_b05_behavior.py --config experiments/B05_behavior/config.json --output work/b05_behavior_replay.json`。仅接受固定人工夹具配置，已有输出拒绝覆盖；结果不是患者实证。实际接口与边界见 `protocols/method_spec_v0.1.md`，源hash和修复前后结果在 `experiments/B05_behavior/`。依赖为现有Python 3.12.5/NumPy 2.4.6；其他版本未测试。


B06复跑：`python -m src.run_method_behavior --output work/b06_replay_unique`，CPU float64、固定人工夹具，目录已存在则拒绝覆盖。模型依赖现有PyTorch2.6.0+cu124；CPU验证不等于CUDA已验证。`from src.method_training import fit_n1_sections` 提供来源角色/整切片特征训练入口，具体契约见method_spec_v0.2。`python src/server_preflight.py`只读机器能力，不安装或启动计算。最终科学运行仍需测量、数据、许可、角色及预算冻结。

B07文件级重放：`python -m src.run_feature_behavior --config experiments/B07_behavior/config.json --output work/b07_replay_unique`。生成固定人工NPZ并执行六模式N1及N3 geometry/四族校准/保存恢复；不是患者数据。`python -m src.run_feature_experiment --config experiments/R0_R1_draft/n1_run.json --preflight`（N3用n3_run.json）只报告缺口，draft不能训练。当前入口从已审计特征开始，未完成WSI编码或optimizer中断续训；真实资源清单见 [B07_RESOURCES](outputs/B07_RESOURCES.md)。

B09固定人工夹具重放：`python -m src.run_b09_joint_field --output work/b09_replay_unique.json`，已有输出拒绝覆盖。使用现有Python 3.12.5、NumPy 2.4.6、SciPy 1.16.3、OSQP 1.1.3；精确有理证书仅针对给定数值问题。复跑不代表真实患者验证，旧R0/R1 draft仍不能启动本版真实研究。

B10固定人工重放：`python -m src.run_b10_scalar_frontier --output work/b10_replay_unique.json`，已有输出拒绝覆盖；适用结构与负结果见B10_RESULTS，不能作为患者性能结论。
