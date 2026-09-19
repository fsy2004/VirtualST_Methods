# B06 N3：固定原子语义的共享参照决策预算

2026-09-19；D020。建议推进一个**待验证的任务机制**：校准一位患者的错误组合所需的共同扰动代价，在固定原子效应对象上报告受限区域的纯度。区域只是同方向原子主张的压缩，不改变效应平均尺度。本批不把该方案认定为原创成果，也不把一般 conformal 排序论证称为新定理。旧 B05 期望 FDP 与固定报告/LTT 仍是对照。

## 问题与最近竞争

要检验的失败是：用于后续取样/区域比较的整片或区域报告可能集中包含错误原子；总体平均 FDP 和点值误差不能表达“这位患者的报告是否大面积出错”。这目前是待真实患者核查的缺陷假说。特别是多个原子共享一个参照，参照偏差可以同时改变多个对比的符号；把它们独立处理或用父区域均值替代原子量，可能隐藏决策错误。这里不声称已有方法已经普遍发生该问题。

已核查的最邻近工作使下列简单创新主张不成立：

- STFlow 已从 H&E 建模整片表达联合分布；§3.2 是 flow matching、§3.3 是空间 denoiser。仅增加联合生成或空间 covariance 不构成差异。正文未在本次所读方法/评价部分建立本方案的原子纯度任务；这是阅读范围内的结论，不是穷尽证明。[ICML2025](https://proceedings.mlr.press/v267/huang25t.html)、[原文](https://arxiv.org/html/2506.05361v1)
- excursion sets 已将“整个区域超过门槛”的联合概率作为选择目标。纯区域、联合错误控制和最大面积也不是新思想。直接基线应包括在同一预测分布上的 excursion 选择。[作者定义与实现说明](https://davidbolin.github.io/excursions/articles/theory.html)
- Mortier 等 AISTATS2026 已约束层级预测集合的节点表示复杂度；§2.2 定义节点数，§2.3 给交换性下嵌套集合覆盖。原任务是一例中的类别集合，不是多原子的同时正确性；不能原样把类标签概率搬成组织 purity。[论文](https://proceedings.mlr.press/v300/mortier26a.html)
- Principato 等 v4（2026-05-27）已将线性聚合一致性/投影用于 multivariate conformal；原族始于2024。Henderson 等 CCLE v2（2025-06-27）已用条件残差 covariance 构造椭球。共同支持一致性与 covariance 校准都必须作为已有对照。[层级CP](https://arxiv.org/html/2411.13479v4)、[CCLE](https://arxiv.org/html/2409.18508v2)
- Patel–Tewari 2026 已做函数空间 conformal 后的 robust predict-then-optimize。其 §3.2 使用 iid 函数、Sobolev 正则性/已知界 B(A)、谱截断与补偿；§3.4 的 regret 需要目标 Lipschitz。ST 的离散计数、边界和配准不自动满足这些条件；本方案只处理实际有限支持，不借它证明连续组织场覆盖。[原文](https://arxiv.org/html/2602.08215v2)

## 七列迁移表

|原问题与估计对象|原条件|目标任务是否满足|直接迁移行为|必须改变的目标/条件|候选修改|可验证后果|
|---|---|---|---|---|---|---|
|STFlow：整片条件表达分布|固定训练/图像特征、计数 prior 和空间 denoising|同类输入；条件分布学好、独立患者与预训练交集待证|直接生成多张表达图，计算区域事件概率|生成误差不等于患者可靠性；不能把采样方差当保证|以固定原子错误组合为 score 对象，直接比较 STFlow 样本式风险|若原生生成+同一校准/报告已同样有效，停止新报告机制|
|Excursion：所有位置超过 u 的最大区域|已给随机场分布；常用潜在 Gaussian/后验联合概率|能借区域事件思想；H&E 条件场尚未得到正确后验|同一基线场上算全区域超阈值概率|允许预定少量原子错误；真实目标是带参照效应；部署无 RNA|共享参照的一维共同扰动预算与 partial-purity oracle|固定边际时改变共享参照方向耦合应改变尾部可行性，而不是固定期望 FDP|
|CCLE/层级CP：covariance 和线性一致性下联合区域|交换或 iid 校准单位；投影/估计独立或对称处理|整患者可作单位；跨来源 shift 不能默认成立|对完整表达/contrast residual 做 Mahalanobis 校准|大且方向仍正确的表达误差不必损害该报告用途|只对实测错误集合计算最小制造代价；不对完整 RNA 误差付预算|与 residual-score 完全配平，检验是否提高同原子纯度下的保留量|
|Mortier：类别集合的有限节点表示|标签层级、嵌套集合、交换校准实例|树压缩可借鉴；一个类别不是多个原子 truth|将合格原子集压缩为最少节点/固定访问顺序|不能将父节点均值解释为每个叶子都正确|父节点输出仍展开为原始叶子方向和 τ；错面积定义不变|同一 union 的压缩前后错误比例严格相同|
|Functional predict-then-optimize：集合内最坏决策|可覆盖函数集合；正则性与可计算 adversary|借 robust 决策思想；不满足其连续场定理条件|有限测量支持上的预测集合后优化|一般 max-error 组合问题昂贵；全残差球可能空泛|利用共享参照+对角形状，把关键 oracle 化为一维分段二次|小例与子集穷举一致；不满足等面积/原子上限则拒绝“精确可算”主张|
|LTT/HCP/SCIP：期望风险、随机新组点覆盖或选择后报告|各自单位/交换性/有效p值/策略条件|B04已分别审计；不能混用保证|保留匹配对象的原生基线|本方案新增患者尾部原子错误用途；不是“更紧 LTT”|一个整患者 scalar score，再在同一合格错误集合上做任意 H&E 报告选择|依赖有效预算事件，不以更多 spots 增校准 K；不同保证分别评价|

## 两个草案与本次取舍

草案一是低秩整片残差场+通用椭球对抗选择。它与 STFlow、CCLE、functional robust optimization 很近，且 q 的量级可随完整原子数增长，通用最坏错误面积还需要组合优化。本批不以“整片联合预测”单独进入代码。

草案二是**共享参照的决策语义预算**，作为当前候选进入小型模型/精确 oracle：同一个参照造成特定秩一耦合；只追踪带效应门槛的错误组合，不拟合整场误差集合后再给它换名字。保留草案一的完整 residual score 作为直接反证对照。此取舍是可实现性与明确任务差异的选择，不是已证明新颖性或优越性。

## 对象、风险与模型

先限定一个预先冻结基因/程序、相同测量尺度、等面积非重叠原子及一个图像预定参照。原子效应 Δ_i=Y_i−μ_R。图像预测给 Δhat_i，固定方向 d_i∈{−1,+1}，仅为 margin m_i=d_i Δhat_i−τ>0 的原子建立候选；τ≥0，等号不报告。Y 是匹配支持的实测表达，不是无噪声细胞状态。

模型的拟议信息流为 H&E patch/context 表示 → expression/contrast mean head → atom scale head σ_i>0 与 reference scale head σ_R>0。参照均值预测和 scale 只由参照图像/固定权重获得；目标 RNA 不进入部署。需要整片表达模型时 STFlow 或相同编码器的直接头可作为底座，不能自动与 N1 融合。σ 表示决策代价形状，不自动解释为真实标准差。

学习可先用训练患者的预测残差构造外层留出预测，再训练一个共享因子 probit 头：给定 t，错误概率 π_i(t)=Φ((d_i t−m_i)/σ_i)，t=σ_R z，z~N(0,1)。整患者错误 mask 的似然是一维积分 E_z product_i π_i(t)^b_i (1−π_i(t))^(1−b_i)，用预定 Gauss–Hermite 节点在 log 空间近似并反传。另有独立 probit/对角 scale/固定 scale 对照。Gaussian 和数值 quadrature 仅为可训练 score 形状，校准覆盖不要求该似然为真实生物生成过程；差模型会降低效用。不能把同患者的拟合内错误当泛化错误训练几何，不能用校准 mask 再训练 head。

新增主要决策用途是尾部控制：一位新患者的所报原子错误面积比例 FDP_atom 超过预定 η 的概率。旧 E[FDP] 单独保留；固定报告的 E[FDP] 只由边际错误率决定，协方差本身不能改进它。也不把尾部概率 α 与 LTT 的校准失败概率 δ 混淆。

## 数学 score 与条件命题

约定 t 为参照误差，原子扰动为 ε_i，则真实对比的候选扰动为 Δhat_i+ε_i−t。对任意错误子集 E，定义

`I_X(E)=min_t { t²/σ_R² + Σ_{i∈E} [m_i−d_i t]_+²/σ_i² }`。

它是使 E 中各个效应主张变错所需的最小二次**决策扰动代价**，不要求其他原子保持正确，也不要求再现表达数值。实测标签只生成 E_true={i:d_iΔ_i≤τ}；score 为 I_X(E_true)。空 E 的 score 为0。

命题一（直接代数）：I_X 对集合包含单调，因为加入错误约束只会增加固定 t 的非负代价，再取最小值仍保持次序。共同误差加到原子和参照不会改变 Δ；这是差异对象的性质，不是新可辨识性定理。

命题二（标准 split-conformal 排序推论）：给定独立训练和固定 score/τ/方向/候选原子规则，K 个校准患者与新患者交换。q 取 K 个 I_X(E_true) 的第 ceil((K+1)(1−α)) 顺序统计量，索引超过 K 时为+∞。则 `P{I_Xnew(E_true,new)≤q}≥1−α`。这是校准和新患者联合抽样下的**边际事件**，不是条件于每次校准集的 PAC 事件。

对输出原子集 S，设 k=floor(η|S|)+1。等面积条件下定义

`J_X(S,k)=min_t { t²/σ_R² + sum of k smallest([m_i−d_i t]_+²/σ_i², i∈S) }`。

若 J_X(S,k)>q，则任何预算≤q 的错误子集在 S 内不可能有 k 个错误。因为 I_X(E_true∩S)≤I_X(E_true)，预算事件上有 FDP_atom(S)≤η。这对依赖 X 和 q 的报告选择同时成立；因此 `P{FDP_atom(S)>η}≤α`。还可直接推 `E[FDP_atom]≤η+(1−η)α`，不能改写成≤η。η=0 给全原子正确事件，但可能无效用。空报告 FDP=0、效用=0。

上述命题的创新地位：排序步骤、事件包含关系与风险分解是已有数学工具的直接推论；仅可说本项目为具体 score/报告契约推导了它们。待研究的贡献是共享参照语义 score、可训练代价几何与相应可算报告机制是否解决真实用途缺陷。独立患者/固定策略、测量匹配与求解正确性有任一缺口，不能引用命题给实际报告担保。

## 精确 oracle 与实施范围

各成本排序等价 `h_i(t)=[m_i−d_i t]_+/σ_i` 排序。断点只需 hinge m_i/d_i 和各未截断线性函数交点；无需不稳定二次求根。每个相邻断点区间内 active 集和前 k 排序固定，总成本是 A t²−2B t+C，A>0。检查 t=B/A 在区间内的投影及有限端点，取全部区间最小值。

朴素实现 O(n²) 区间，每区间 O(n log n) 排序，总 O(n³ log n)、O(n²) 存储；它是多项式但不是大规模全片就绪。首版 **最多24个候选报告原子/患者报告 episode、等面积、一个固定参照/程序**；超过界限明确拒绝，不把服务器型号当可扩展性证明。校准 episode 的选取规则必须预先由图像/坐标固定，与部署完全相同；不能从患者标签挑24个容易原子。该限定支持受限区域验证/取样报告，不支持全片所有spots。未来 sweep 结构或安全对偶上界需单独实现/证明。

首版可用 `Fraction.from_float` 把输入浮点数视为精确有理数，所有断点、顶点、能量和 q 比较使用有理数；不把普通浮点容差称作认证。模型输出的测量/数值语义按输入定义，有限浮点表示本身仍不等于无误差生物量。不等面积需带权 knapsack 类 oracle，本批不支持；不能平均面积偷换 count purity。

拟议接口：`semantic_error_score(margins, directions, atom_scales, reference_scale, error_mask)`；`calibrate_semantic_budget(patient_scores, patient_ids, alpha, declarations)`；`minimum_flip_energy(..., k, equal_atom_areas)`；`select_semantic_reports(fixed_candidates, fixed_order, model_geometry, budget, eta)`。推断无 Y 参数；评价单独展开所有原子后读取 Y。神经 head 的 train/inference 接口也必须分开，部署返回正 scales 与固定方向，不接校准标签。

## 反例、否证与最近的廉价替代

1. 预测10、真值100且τ=1时，表达 residual 很大但方向主张仍正确；semantic score 不应为该原子付错判成本。这不是 point accuracy 改善，必须另报表达误差。
2. 区域两原子效应为(3,−1)、阈值0，父均值为1；报告“区域均值为正”不能展开成两个原子都为正。语义保持压缩必须仍记一个错误。
3. 在固定边际误差率下，独立错误与同一参照造成的集中错误可以具有相同 E[FDP]、不同 P(FDP>η)。这种解析差异不能代替真实患者耦合实证。
4. 参照 σ_R→0 时应退化为独立原子代价，I(E)=Σ m_i²/σ_i²；共同误差方向相反时，同时翻转成本应高于把两个边际最坏情况强行拼接。
5. 错误的几何可使 q 很大、报告全空；不允许删除困难患者或放宽 η 来制造成功。若固定形状/直接 probit、原生 residual-score、STFlow+同校准、excursion/适用 structured CP 在匹配对象/参照/原子预算/调参机会下同样有效，则不能声称实质方法收益。

第一层行为核验：oracle 对小子集穷举、I包含单调、同边际不同尾部、原子压缩不变、严格tie/∞/未知患者/不等面积/上限。第一层真实否证：共享参照错误在预定困难区域是否造成可重复尾部集中；新 score 是否在同 tail-risk 下保留更多原子/稀有区域，且不只来自更多拒绝/更易episode。小患者数、参考/编码器污染、独立校准缺口继续按原prompt登记。

### 独立审查新增的强简单对照

令单原子最小错判能量 `v_i=m_i²/(σ_i²+σ_R²)`。`I_max(E)=max_{i∈E}v_i`（空集合0）和 `I_sum(E)=Σ_{i∈E}v_i` 同样是包含单调的整患者 semantic score；它们不要求真实错误独立。对应 k-error oracle 分别只是 S 内第 k 小 v 与前 k 小 v 之和，计算成本更低。共享参照候选必须在相同对象、几何、患者、候选域及 tail risk 下超越它们；它们都能使用同一 split-conformal 排序，不应只与B05保守 Hoeffding 界比较。

另保留完整 contrast residual 对照 `R_X(r)=min_t[t²/σ_R²+Σ_i(r_i+t)²/σ_i²]`，用闭式 `C−B²/A` 计算。对同一几何和实测错误集 E，有 R_X(r)≥I_X(E)，因为再现实测 residual 是制造 E 的一种可行扰动。因此同一校准患者上的 q_sem≤q_res，**只说明共享 oracle 下的合格报告集合族包含**。固定顺序贪心可能先接受一个阻挡其他区域的候选，实际输出效用不保证单调；不能据集合包含宣称经验优势或算法最优性。

### 本批代码与实际行为验证

实现为 `src/n3_semantic_budget.py`、`tests/test_n3_semantic_budget.py`。核心 API 已固定：

```python
from fractions import Fraction
from n3_semantic_budget import (
    SemanticGeometry, SemanticCandidate, calibrate_semantic_budget,
    semantic_error_score, select_semantic_reports,
)

# 只演示人工行为；margins来自冻结预测器的d*Delta_hat-tau，不能用实测RNA选原子。
geometry = SemanticGeometry(('a','b'), (1.,1.), (1,1), (1.,1.), 1., (1.,1.))
score = semantic_error_score(geometry.margins, geometry.directions,
    geometry.atom_scales, geometry.reference_scale, [False, False])
budget = calibrate_semantic_budget([score]*9, [f'P{i}' for i in range(9)],
    Fraction(1,10), fixed_before_calibration=True,
    patients_exchangeable=True, calibration_disjoint=True,
    score_family='shared_reference')
result = select_semantic_reports(geometry,
    [SemanticCandidate('AB', ('a','b'))], ('AB',), budget, eta=0.)
```

预算显式携带 `score_family`，选择器据此配对 oracle，避免把一种 score 的 q 用到另一种 oracle。支持 `shared_reference`、`residual_shared_reference`、`marginal_max`、`marginal_sum`。`semantic_marginal_score(...,mode)` 和 `marginal_flip_energy(...,k,atom_areas,mode)` 返回精确 Fraction；`full_residual_score(r,scales,reference_scale)` 是完整残差直接对照。它们不是四个候选新方法，而是同一候选的必要强反证基线。

`minimum_flip_energy(...,k,atom_areas)` 返回包含精确 Fraction 能量/参照 witness/原子索引的 `FlipCertificate`。科学结果记录应保存分子与分母；float 转换只用于显示，不参与安全判定。`select_semantic_reports` 保留完整原子ID和方向，拒绝重名支持、异面积、非同向压缩和重叠输出；tau、参照定义、程序/预处理以及候选域来源由外层冻结协议持有，不能只拿geometry数组替代这些定义。

`SharedReferenceGeometryHead(in_features,hidden_dim=32,scale_floor=1e-3)` 的 forward 只接 atom_features、reference_features、可选固定reference_weights，返回 atom_scales/reference_scale。`shared_reference_probit_nll` 用固定Gauss–Hermite节点学习几何，要求 margins/directions 已 detach，防止 uncertainty 训练改动候选选择/效应方向；每患者一个联合 likelihood，外层再等患者平均。算术无限/NaN明确报错。这是模型头和推断模块，尚不是完成数据适配的科学训练结果。

测试轨迹：初次模块缺失RED后实现；新增max/sum/full-residual直接对照先导入失败后实现；冻结margin边界先出现未拒绝失败，再加入明确检查。最终本子任务13项测试全部通过，含独立的“枚举错子集+枚举active sets” oracle、1e−30精确边界、未知患者、K不足返回∞、共享因子相同边际/不同尾部、反向传播及double精度gradcheck。最后测试体1.220s；人工24原子一次oracle检查301区间，wall约0.139s，仅为一次计算行为记录（work/b06_n3/oracle_24_timing.json），不能推算服务器速度或全片规模。无真实患者训练、选择优胜结果或科学有效性证据。

随后独立审查复现P1：字符串ID容器被逐字符当患者，且N/A、UNK、unresolved、not_audited未被全部拒绝。新增回归先出现6个失败子项，修复为明确list/tuple容器并复用`method_contract.UNKNOWN`；同一保护覆盖患者、原子、候选和访问顺序。修后14项测试通过。该错误会影响所声明校准人数，已修复，但身份清单仍需来源审计，ID非占位不证明是独立患者。旧13项和集成run01按修复前历史保留，最终复跑/hash由主代理登记。

## 检索及实现边界

7关键词+16次主站/源码元数据读取，包含2次未取到正文；不是系统检索饱和。六份原文/作者说明缓存、四份repo元数据已留work/b06_n3及hash。STFlow、excursions repo API未识别许可证；reconciliation与FPO API标MIT，但未读LICENSE正文或固定源commit，不能直接复用源码。所有本批算法实现自行透明编写，第三方论文PDF/缓存不进入Git。检索日志和同研究族抽取保留版本信息；未把2024族的2026更新计作全新独立研究。
