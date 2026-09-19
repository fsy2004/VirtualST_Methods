# N1/N3 原创方法候选与实施准备

2026-09-19；本批按用户D020将重心转为方法、理论和代码。H800或RTX PRO 6000作为后续证据链的算力选项，当前没有租赁、远程启动、安装或新数据/权重下载。

## 可审查结果

|候选|本批形成的技术方案|实质差异需证明什么|当前最大风险|
|---|---|---|---|
|N1|计数双条件关系目标、相容神经交互场、图覆盖、关系不被点损失改写的水平恢复|在同网络/同信息条件下，超越直接条件模型与简单count/context/乘积准矩；改善可解释的关系用途|一般NB破坏Fisher条件law；保护也阻止点监督修复关系错误；可能只是已知估计器的实现组合|
|N3|错误集合的语义代价、可训练共享参照几何、患者校准、一维精确报告oracle|与max/sum单原子score、完整残差预算及同生成底座比较，证明固定原子纯度下有额外用途|独立校准K与患者shift；最初仅≤24等面积原子/单参考；简单semantic score可能已经足够|

N3的任务—推断机制差异目前更具体，N1保留但对直接等价更严格检查。不把这项判断当真实性能排序，不强行合成一个模型/论文，不增加第三路线。Nature Methods的检查落实在完整规范中，当前没有“达标”判断。

完整设计： [method_spec_v0.2.md](../protocols/method_spec_v0.2.md)，包含对象/信息流、推导、训练/部署、成本、R0–R4证据链、对照、压力/确认/复现、服务器实施顺序及未冻结字段。七列跨领域迁移和2026竞争来源：[N1](../literature/mechanism_n1_b06.md)、[N3](../literature/mechanism_n3_b06.md)、[独立竞争](../literature/competition_b06.md)。

架构图为可编辑 [SVG](B06_METHOD_ARCHITECTURE.svg)，生成器 `src/draw_method_architecture.py`；渲染预览在被忽略的 `work/b06_root/architecture.png`，已目视检查文字、路径和边界。图示的是候选方案，不含虚构真实结果。

## 模型与复跑

核心实现：`src/n1_conditional_field.py`、`src/n1_product_moment.py`、`src/n3_semantic_budget.py`。前者可微条件目标与双分支神经场；后者可微几何head与有理精确推断，并保留marginal_max/sum/full_residual对照。官方理论转移与自行透明实现分别注明，没有复制未核许可代码。

`src/method_training.py`连接已审计的整切片特征/原counts：`fit_n1_sections`绑定train角色、数值行与来源患者，固定基因/spot顺序及support hash；两个optimizer、患者等权、step/wall上限和明确完成状态。`predict_n1_features`无RNA参数，断连图撤下点输出。来源/hash只是声明一致性，不能证明真实来源；CUDA代码路径尚未实测。调用见方法规范的实施入口。

```powershell
Set-Location 'C:\Users\fsy\Desktop\VirtualST_Methods'
python -m unittest discover -s tests -v
python -m src.run_method_behavior --output work/b06_replay_unique
python src/server_preflight.py
```

人工集成运行各分支3步，9次optimizer更新、固定seed，无参数搜索。N1关系在level更新后逐值保持，重建double contrast误差约1.25e-16，checkpoint回读一致；N3head梯度和精确oracle可调用。结果与源hash见 `experiments/B06_behavior/`。这些不是跨患者训练、校准成功率或真实性能证据。preflight只读当前运行时，不验证服务器吞吐或授权。

最终110项测试通过；独立训练入口审查进一步修复包导入、字符串计数ID容器、非法counts类型及optimizer后非有限参数不得返回成功。修复前失败和修复后实际输出均保留，没有用全量通过掩盖反例。

## 独立审查改变了什么

- N1直接logZ相减在极端odds出现负NLL，修为以观测表为锚的精确权重递推，未截断支持。
- N1断连图有额外component×gene自由度，当前点head无法补全；限定为关系输出，不能强连组织空隙。
- N1独立NB下均值关系与条件分布目标可以不同。规范撤下把Fisher held-out NLL单独作为普遍主终点的建议；真实用途与测量先定对象，再冻结端点。
- N3字符串患者容器被误拆成多个单位、漏拒部分未知ID，已先复现后修复并独立重测。
- N3同geometry下semantic预算可行族包含完整残差方案，但不能据此声称贪心效用必增；max/sum简单semantic对照进入实现。

完整证据及负例见 [独立审查](../literature/b06_independent_review.md)。代理一致不算科学验证；这里的审查贡献是实际发现错误、构造反例和核算小例。

## 实施前还缺什么

原始来源/患者/切片/坐标/物理尺度、编码器许可与预训练交集、基因/程序/参考/阈值、真实主端点及患者拆分尚需闭合。模型层已准备，原始WSI到合法固定特征的全流程尚未验证；不能提交服务器就宣称真实实验可直接启动。N3所有fit之外还需足够独立calibration患者，GPU不能增加独立样本数。

下一步围绕这两个具体方法连接审计后的特征，先做R0/R1最小真实否证；数据许可或大资源要一次给具体大小/用途/替代清单，再进入获授权的运行。方法和公平对照无须等待租卡才能完善。正式规模、hyperparameter搜索总额和确认队列在真实测量/小批计时后冻结；任何真实主线改变仍由用户决定。
