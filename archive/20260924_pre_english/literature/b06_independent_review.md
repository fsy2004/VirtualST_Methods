# B06 独立理论与实现审查

日期：2026-09-19；审查者：独立竞争/反例代理。依据 D020、原始 USER_RESEARCH_PROMPT 全文、当前 PLAN、两份 mechanism_b06 文档及对应源码。本轮不新增网络，不运行真实数据，不改方法作者源码。审查结论针对计算与条件命题，不能代替真实缺陷、有效性或新颖性证据。

## 结论与必须处理项

- N3 的固定原子错误集合预算能够导出同时选择后的患者尾部 FDP 控制；下述条件和严格不等号不可省略。未发现 oracle 的代数阻塞。它不是 RNA 置信区间，也不是条件于已实现校准集的 PAC 保证。
- N1 的精确条件四格似然、双差分兼容性、等患者归一与梯度保护在已审实现中相符；这些构件本身具有明确直接来源。实质贡献尚需与同网络的标准条件模型、普通分头和下述 NB 均值矩替代比较。
- **已复现并独立验收修复的 P1：N3 `_ids` 原先接受字符串并逐字符计患者，且接受已知未知占位符。** `calibrate_semantic_budget([0]*9, 'ABCDEFGHI', Fraction(1,10), 三个声明=True)` 原先返回 `n_patients=9,q=0`；`['N/A']`、`['UNK']`、`['unresolved']`、`['not_audited']` 原先各被接受。作者改为明确 list/tuple 并复用项目未知值规则；06:57 UTC 本审查者重跑这5例均被拒绝，同时9个合法患者仍返回 q=0。原错误能把一个 ID 错当九名患者，保留负记录，不仅是显示问题。
- N1 断连比较图的额外 gauge 是实施范围缺口，不能靠增加 GPU 消除。作者已在源码返回状态中注明 `connected_spatial_and_gene_design_required`、`connectivity_audited_here=False`，断连只发布关系；运行入口仍须把设计审计与点表达发布绑定。

## N3：同时选择命题的完整证明

固定一位患者的有限候选域 U、单一预定参照/程序、正 margin 与 scales、等面积原子、固定方向。真实错误集合为 `E={i:d_i Delta_i<=tau}`。定义

`I(E)=min_t[t^2/sR^2 + sum_(i in E) [m_i-d_i t]_+^2/s_i^2]`。

对 E1 包含于 E2，固定 t 的代价逐点不减，故 `I(E1)<=I(E2)`。对任意 S 和 `k=floor(eta*|S|)+1`，有限最小值可交换：

`J_k(S)=min_(A subset S, |A|=k) I(A)`。

这正是每个 t 上挑 k 个最小 hinge 代价的 oracle。若 `I(E)<=q` 且 S 中至少有 k 个错误，取 `A subset E intersect S, |A|=k`，则 `J_k(S)<=I(A)<=I(E)<=q`。所以 **`J_k(S)>q`** 排除这种错误配置，保证 `FDP(S)<=eta`。论证对 U 内全部 S 同时成立，故可以依赖 X、q 选择 S，无须对这些 S 再做 Bonferroni。等号不能认证。

现有 selector 对互不重叠的各区域分别认证，再报告并集。每个区域在同一个 `I(E)<=q` 事件上满足 FDP<=eta，因此并集错误比例为区域大小加权平均，也<=eta。无需假设区域错误独立。逐区域要求可能比直接认证并集更保守；当前实现不宣称最优保留量。

独立训练、固定 score/候选规则、K 个校准患者与新患者交换时，q 为第 `ceil((K+1)(1-alpha))` 顺序统计量，越界则无穷。由标准 split-conformal 排序有 `P(I(E_new)<=q)>=1-alpha`，从而 `P(FDP(S_new)>eta)<=alpha`。概率同时涉及校准样本与新患者，不是每次校准集上的条件保证。又有 `E[FDP]<=eta+(1-eta)*alpha`，不能写成<=eta。

该推导不要求患者内 atoms 交换或独立，也不要求 probit/高斯形状为真实生成机制。几何差会降低效用。需要固定同一种患者 episode 生成规则；不能校准一个 episode 后多次试不同程序、参照或困难区域，挑最好的一次仍声称同一患者保证。若一次患者输出多个 episode，要重新把整套部署输出定义为患者 score 对象或显式配置联合控制。

`alpha`、`eta`、tau、域选择、程序、参照、score family、geometry fit 版本与校准患者必须在实际运行清单中绑定。当前布尔声明和 dataclass 仅表达条件，不认证数据使用历史。K 不足得到 q=inf 时必须全拒绝，不能用 spots/多片/重复种子补 K。等面积、最多24原子是本版 oracle 的实施范围，不是全片报告能力。

## N3：相对全残差 score 的可证优势及其边界

固定同一几何，设真实对比残差 `e_i=Delta_i-Deltahat_i`，全残差直接基线为

`R(e)=min_t[t^2/sR^2+sum_(all i)(e_i+t)^2/s_i^2]`。

若 i 属于真实错误集合，则 `d_i e_i<=-m_i`。固定 t 时，`epsilon_i=e_i+t` 满足 `d_i epsilon_i<=d_i t-m_i`；在这一半空间中最小平方代价正是 `[m_i-d_i t]_+^2`。因此对每个 t，全残差代价至少是错误集合所需代价，进而 **`I(E)<=R(e)`**。

使用同一校准患者、候选域、几何及顺序统计量规则，有 `q_semantic<=q_residual`。若两个方法使用同一 J oracle，则全残差可认证的集合族包含于 semantic 可认证的集合族。这是固定几何下的可行集合包含关系，不依赖真实高斯分布。

此结论不保证任意 greedy 顺序实际保留面积更大：较低 q 可能使前面的重叠小候选先被选中，排除后面更大候选。也不适用于重新训练不同几何后的机械比较；K 太少两者都为无穷时没有非空效用。这个推导是投影与单调性的直接结果，不能单独称原创理论或实证优势。

## N3：必须保留的更廉价 semantic 对照

取单原子代价 `v_i=m_i^2/(s_i^2+sR^2)`。以下两种集合 score 均单调，不需要错误独立：

1. `I_max(E)=max_(i in E) v_i`，空集0；其 k-error oracle 是 S 中第 k 小的 v。
2. `I_sum(E)=sum_(i in E) v_i`；其 oracle 是 S 中 k 个最小 v 之和。

对它们各自作同一患者级校准，上面的同时尾部 FDP 证明仍成立。作者已加入对应 `semantic_marginal_score`、`marginal_flip_energy` 和 score-family 分派。应在相同 mean、原子域、训练患者与调参机会下比较：共享参照联合几何相对 max/sum 的收益，才能与“只惩罚语义错误、不惩罚仍正确的大残差”的一般收益分开。若简单 score 已同样有效，应收缩共享参照机制贡献，不必淘汰 N3 问题。

匹配对象的 LTT 对照可使用患者指标 `1(FDP>eta)`；旧 E[FDP] 保证与新尾部保证不相同，不能按同一目标宣布胜出。任何 mean head、STFlow/完整残差头都须在独立训练资料内拟合，不能用校准错误 mask 继续学 score。

## N1：可识别对象与保护机制的代价

独立 Poisson 四格在固定行列边际后为经典非中心超几何族，充分统计量为左上格，参数为 double log-contrast；NLL 梯度为条件均值减观测格，曲率为条件方差。重叠四格的求和是 composite likelihood，不使 quartet 成为独立统计单位。

共享场 H 的设计是 `D(H)=B_s H B_g^T`。两个图连通时 rank 为 `(n-1)(G-1)`，核为行项+列项；断连时 rank 为 `(n-c_s)(G-c_g)`，会出现更多不可见自由度。比如两块各两个 spots、两个 genes：第一块每 spot 均值(1,1)，第二块均值(2,1)。所有块内 double contrast 都为0，H=0可拟合全部关系；但行项+全片列项不能恢复两块不同的基因比值。可选择只发布块内关系，或另外设计/证明 component-aware gauge；不能强连跨组织空隙来制造可辨识性。

`logmean=stopgrad(H_tilde)+row+column` 严格保持全部 double contrast。因此点表达损失不能修复关系场的 interaction 错误，也失去这部分绝对计数监督。保护是可检验取舍，不是免费改进。最强直接替代应为同 encoder/参数/quad 设计的标准条件网络+普通独立 level head、允许联合训练的模型、简单 centered/CLR 与条件 multinomial；若保护仅靠额外容量或训练差别取得收益，不支持新机制。

输入完整支持声明不证明实际完整；任意 minibatch 重新双中心会改变 gauge。冻结 image feature/context 的 detach 已阻断隐藏 encoder 梯度，但外部 fit loop 仍须按同一完整 source section 支持处理并登记患者/切片。

## N1：不依赖 Poisson 条件律的廉价均值矩对照

主代理提出仅作为直接对照的乘积 quasi-loss：`A=Y_ig Y_jk`、`B=Y_ik Y_jg`，`l(delta)=A exp(-delta/2)+B exp(delta/2)`。条件于输入 X，若 `a=E[A|X]`、`b=E[B|X]` 均正且有限，则期望损失严格凸，唯一最小值 `delta*=log(a/b)`。若各对交叉细胞 covariance 为0，a、b 等于均值乘积，最优值恰为均值 double log-contrast；独立 NB 亦满足。这说明 Poisson 条件律失配本身不够支撑新机制优势，必须比较这类简单矩目标。

边界与反例：

- 若交叉 covariance 非零，目标变为 `log((mu_ig mu_jk+cov_A)/(mu_ik mu_jg+cov_B))`，不再是均值 contrast。
- 若 a=0 或 b=0，最优值在无穷边界；两者皆0完全无信息。有限样本乘积稀疏、重尾及方差是效能问题，需预先处理，不能删掉零信息患者。
- 行列水平是 a、b 的共同乘法权重；逐 X 的理想最优值不变，但共享网络/模型错设时各 X 权重改变整体最优模型。因此不是观测条件似然意义的 nuisance 消除。
- **不能用 RNA 的 A+B 随机归一化而默认目标不变**：A恒1，B取0或3各半（四格三项恒1，另一项取0/3，所有交叉 covariance 为0）。原最优值 `log(2/3)`；除以 A+B 后 `E[A/(A+B)]=5/8`、`E[B/(A+B)]=3/8`，最优值 `log(5/3)`，方向反转。RNA 自适应 weights 需单独证明，固定图像权重不改变逐 X 条件目标。

这是解析直接替代，当前未检索其专名/优先权，不称原创。主代理随后透明实现为 `src/n1_product_moment.py` 的小型对照原语，未增加新的候选研究分支。若原条件机制只比错误的 Poisson 基线强、不能胜过该矩对照，必须收缩方法贡献。

**统一规范的终点风险（已回应，独立复核关闭文档缺口）：** 当观测不满足 Poisson 时，Fisher 条件 held-out NLL 与均值 double-log contrast 不是同一估计对象。独立几何 NB、均值 [[1,2],[3,6]] 的均值 contrast 为0；在四个边际皆1的事件下，真实条件 odds 为6/7，Fisher条件NLL的最优参数为log(6/7)。因此它会惩罚均值目标正确的 moment 参数0。已核 `protocols/method_spec_v0.2.md` 统计段明确区分两对象、保留此反例、要求R0按科学用途与测量契约确定对象并在R1前锁定终点；不允许按结果择优，也不把噪声计数log ratio当真值。配平矩阵现已显式列入 product-moment 及 N3 marginal_max/sum。此次回应修正了设计表述；真实主终点及其测量依据仍待冻结，并未因此完成真实验证。

## 已执行的定向验证

2026-09-19 UTC，使用本机已有 Python/PyTorch，`python -B`，无科学训练。未重跑全量测试。

- 上述 ID 错误已实跑复现并验收修复；精确输入/返回见首节。修复后独立5个拒绝案例和1个正常路径通过。其余身份声明也不能代替 accession/source 审计。
- seed=611 的10个新增四原子有理数几何，每个 k=1..4，精确 oracle 共40次与小规模子集/主动集穷举参考一致。参考求解器来自已审测试模块，新增 fixtures 由独立审查指定；不能称第二套独立生产实现。
- 四原子(方向++--)、两段 disjoint 报告、eta=1/2、q=3/4，枚举全部16错误 masks；共享参照/max/sum预算内分别3/4/3 masks，所有输出并集 FDP<=eta。这是有限行为夹具，不是对一般定理的替代。
- 定向7测试通过，测试运行3.056秒：N1两表梯度、point梯度隔离、relation/encoder隔离、患者等权和零信息保留、完整支持/无RNA推断接口；N3严格边界/无穷预算与匹配 max/sum score oracle。
- 主代理补入 product-moment 对照后，独立阅读其源码/4测试并运行：`python -B -m unittest discover -s tests -p test_n1_product_moment.py -v`，4项通过，测试时间0.905秒。最初用 `tests.test_n1_product_moment` 模块路径调用失败（tests 非可导入包），改用 discover；不是实现失败。计数/梯度公式与上述解析一致，无新增主要数学阻塞。

可进入下一层的是已有条件推导、可运行原型和明确反证设计。尚不能认证真实患者交换性、数据独立性、尺度匹配、episode用途、信息可得性、非空报告、泛化或实质创新；下一真实否证应优先对最简单足够替代开展配平比较。
