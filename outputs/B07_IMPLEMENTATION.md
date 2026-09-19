# B07：配平对照、文件入口与状态重放

2026-09-19；接续D022，服务N1/N3已选机制。代码从审计后的特征文件开始可运行；真实H&E编码器、原图配准与科学冻结尚未完成。没有真实训练、方法胜出、新颖性或Nature Methods达标结论。

## 本次补齐

|部分|实际实现|仍不能据此声称|
|---|---|---|
|N1配平训练|同公共网络、相同初始化，conditional、Poisson、NB、product-moment、protected、joint六模式；额外提供显式可选product_protected。患者等权，点损失在Poisson/NB/joint中正常更新关系分支；报告active参数、NB额外G个dispersion及实际预算|这些是透明原生目标对照，尚未复现虚拟ST官方强竞品；相同学习率的一次人工运行不是充分调参比较|
|N3完整角色链|mean-fit／geometry-fit／calibration／evaluation四组患者隔离；共同mean/geometry下分别校准shared-reference、max、sum、full-residual；空episode保留患者；固定预测后才读评价RNA|每族边际保证不能变成看校准结果挑一族后的联合保证；4路划分消耗独立患者|
|文件适配|feature和RNA分别存NPZ；有序ID、文件bytes/hash、来源/角色、完整支持、程序/参照/contrast transform核对；拒绝pickle、越界路径、额外标签键、展开超额、虚假数组尺寸和加载后改manifest|声明和hash不能证明原图/患者/尺度、RNA测量真值或预训练无污染|
|运行与恢复|冻结配置+manifest+源码hash；新目录拒绝覆盖，失败保存；步数/协作墙时双上限，剩余总预算传给fit；tensor-only checkpoint安全回读；N3保持校准量化与已预测episode锁|不提供训练中途optimizer断点续训；当前是完成模型/校准状态恢复，不是跨硬件确定性保证|

N1关系单目标不发布未训练水平。完整点监督不被错误施加“比较图断连即禁止点值”的限制；protected读出仍按已证明条件限制。不同目标的raw loss不可当统一性能排行。保护目标的关系参数与conditional直接版本一致，是必须承认的计算等价；额外水平头或更好PCC本身不证明新机制。

N3首次实现限制为一个程序/参照、每患者一个预定episode、≤24等面积目标原子、≤256候选及≤4096参照原子。超限拒绝，不自动截断；数量规则必须在看校准标签前固定。GPU不能解决独立患者不足或oracle复杂度。

## 运行入口

在项目根目录运行；不安装、不下载：

```powershell
python -m src.run_feature_behavior --config experiments/B07_behavior/config.json --output work/b07_replay_unique
python -m src.run_feature_experiment --config experiments/R0_R1_draft/n1_run.json --preflight
python -m src.run_feature_experiment --config experiments/R0_R1_draft/n3_run.json --preflight
python -m unittest discover -s tests -v
python src/server_preflight.py
```

第一个命令严格只接受固定人工配置，生成小型人工NPZ并运行六个N1目标各2步、N3 geometry 2步，合计14次优化更新，之后保存/安全回读/无标签预测。不是以真实患者名字包装的模拟表达。两个R0/R1配置刻意为draft；preflight返回尚缺材料、`arrays_read=0`，执行接口拒绝直接训练。服务器preflight仅读环境，不租卡或启动任务。

实际文件运行：`python -m src.run_feature_experiment --config <frozen_run.json> --output <new_output_dir>`。JSON schema、精确NPZ键、训练/推断接口和冻结字段见 [method_spec_v0.2.md](../protocols/method_spec_v0.2.md) 的B07接口补充；可参考重放生成的manifest。N1恢复用`restore_n1(run_directory, mode)`；N3用`restore_n3(run_directory)`，均校验源码、manifest snapshot、checkpoint，N3另核完整校准metadata。权重、NPZ仅在忽略的work/data目录，不入Git。

## 实际验收与失败保留

最终全套142项测试通过（原110+新增32），并保留首次全套的一项失败：Windows本机monotonic时钟实现为GetTickCount64，报告分辨率15.625 ms；1e-12秒的测试预算不一定在一次极小fit内跳动。新测试改为受控时钟验证预算门槛，没有扩大科学预算或修改模型。原B06源与测试hash保留。

独立审查实际复现并关闭两项缺口：字符串`'false'`误触发标签读取、内存manifest修改后继续保留旧文件hash。严格布尔和每次入口核冻结签名后，同一反例均在数组读取前被拒绝。另补NPY header尺寸检查、N1零步模型发布拒绝、N3空episode／重复校准／已预测episode更换防护，以及完整pipeline和整份snapshot回读校验。

固定人工文件集成run01已成功；随后把外层剩余墙时传入fit，按同一配置必要重跑run02并保留两次结果及源码hash。六模式共同初始化一致，N3评价标签在预测保存前未打开，完整pipeline恢复得到相同预测signature。该人工例四族选择相同，不能据此声称共享参照更优。执行日志、摘要、来源和回归记录在`experiments/B07_behavior/`；审查见[B07_INDEPENDENT_REVIEW.md](B07_INDEPENDENT_REVIEW.md)。

## 真实实施仍缺的具体事项

[资源清单](B07_RESOURCES.md)已将ST-Net源清单闭合为273文件、68片/23患者；纠正`*_Coords.tsv.gz`为肿瘤注释、`spots_BT*.csv.gz`才是spot坐标。每患者两片核心材料加metadata为510,205,571 bytes，仅是未选定科学纳排的成本场景。Phikon一份权重345,579,424 bytes，实体/用途/接受条款资格仍未知；未下载或代接受。原始标尺、配准与预训练重叠仍须核，已有HER2ST B1不重复下载。

在这些前提闭合后，按已有R0/R1协议固定估计对象、基因/程序/参照/τ、患者角色与内层调参机会，先做真实缺陷和机制否证，再决定是否扩大。N1不能用NB下失配的Fisher NLL独自判断均值关系；N3 alpha=.10至少需9名独立校准患者才可能得到有限q，仍不保证有用报告。当前没有最终确认数据或完整官方竞品训练。

本次补齐改变的是实施可审查性，没有新增论文科学主张、改选N1/N3或恢复A1–A3。下一步不能靠继续堆接口或增加GPU掩盖尚无真实缺陷证据。
