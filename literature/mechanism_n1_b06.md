# B06 / N1：从局部表达差异到条件交互场

2026-09-19；D020；7关键词查询、16次直接原文/官方来源读取，预算停止。已完整恢复原始prompt、PLAN/STATE及D019–D020。机制审查后经主代理授权完成小型CPU张量原型，见§9；无真实数据/权重下载、安装、服务器运算。本稿提出一个可否证范式，**没有证明真实缺陷存在、方法优于直接条件模型或具备已确认新颖性**。

## 1. 两个草案及当前选择

|草案|核心对象/机制|关键反证|决定|
|---|---|---|---|
|A：每患者每基因的空间分配模型|独立Poisson计数条件于某基因在患者/切片的总数，得spot多项分配；消去该患者该基因的共同乘性水平|spot捕获/暴露差异仍在概率中；普通conditional Poisson/multinomial已实现核心思想；绝对水平不能由分配恢复|保留为直接基线，不单独发展架构或创新主张|
|B：同片spot×gene条件交互场|对2 spots×2 genes四格行、列边际条件化；学习不含行/列乘性项的局部log odds ratio。以完整神经交互场保证四元组相容，用可审计空间×基因比较图决定关系覆盖，点表达层与关系训练隔离|Poisson/乘性可分性不成立即失去精确消除；删除行列效应也删除同形态不可区分的生物变化；标准条件log-linear/CLR或普通分头训练可能完全解释收益|本批唯一建议进入数学/张量原型的草案；框架差异与价值待实验，不能把条件似然本身叫新方法|

这比B05固定矩二次惩罚改变了观测模型和识别对象。它没有依赖context/MoE/DRO/Hodge模块堆叠；标准条件模型是必须正面对照的最近基线，不以其年代早为由忽略。

## 2. 有后果的缺陷假说与边界

假设某些局部表达关系预测错误来自模型拟合spot共同深度/总量与患者×基因共同水平，却未准确学习形态×基因交互。这是**待在真实患者检验的机制假说**；现有论文没有报告条件化结果，不等于已确认失败。

对患者p同一切片的spot i与gene g，考虑观测模型

`Y_ig independent Poisson(mu_ig), log mu_ig = u_i + v_pg + H_theta(I_i,g,C_p)`。

u_i是所有基因共享的spot乘性项；v_pg是同片/同患者所有所选spots共享的基因项。它们可包括捕获、RNA总量、整体基因活化或其他生物成分，**不能未经证据就称纯技术nuisance或“净化”**。当前可分性和Poisson抽样仅是条件命题的假设，非已知ST事实。

目标是

`delta_(ij,gk) = log(mu_ig mu_jk / (mu_ik mu_jg)) = H_ig-H_ik-H_jg+H_jk`，

即基因g相对k的空间log-fold-change。它不等于单基因`mu_ig-mu_jg`、跨患者基因水平或真实细胞状态；不要求某个k是恒定housekeeping gene。用途候选为定位预定义基因/程序间的相对空间变化，是否足以回答科学问题必须与点表达用途分别判断。

H&E缺失的信息不能靠条件化创造。若两个世界H&E相同而H的交互项相反，则两世界的正确delta相反；本范式也不能同时恢复，必须限制适用范围或承认不可预测。

## 3. 精确四格条件分布、梯度与失效

设四格为`[[a,b],[c,d]]`，行和`R1=a+b,R2=c+d`，列和`C1=a+c,C2=b+d`，总和`N=R1+R2`。固定这些边际后只剩`T=a`：

`L=max(0,R1+C1-N), U=min(R1,C1), T∈{L,...,U}`。

独立Poisson概率中的`exp(-sum mu)`不随可行表变化，u/v的指数只取决于固定边际而消去；余下对数权重为`t*delta-log[t!(R1-t)!(C1-t)!(N-R1-C1+t)!]`。因此与下列Fisher非中心超几何分布等价：

`b(t)=log binom(C1,t)+log binom(N-C1,R1-t)`；

`logZ(delta)=logsumexp_(t=L..U)[b(t)+t*delta]`；

`P(T=t | margins,H)=exp[b(t)+t*delta-logZ(delta)]`；

`ell(delta)=logZ(delta)-a*delta-b(a)`。

直接微分给`ell'(delta)=E_delta[T]-a`，`ell''(delta)=Var_delta(T)≥0`。有限支持且L<U时，有限delta下方差为正；L=U时ell恒为0，完全无信息。零行/列边际通常导致这一退化，不能添加伪计数再宣称精确条件似然。以上是标准条件分布/指数族微分，不是新定理。[SciPy官方公式](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nchypergeom_fisher.html)、[Fog作者说明§3–4](https://cran.r-project.org/web/packages/BiasedUrn/vignettes/UrnTheory.pdf)

计算可用loggamma组合数+分块logsumexp；相邻未归一化权重之比为`exp(delta)*(C1-t)*(R1-t)/[(t+1)*(N-C1-R1+t+1)]`。实现须区分Fisher与Wallenius分布。精确成本为每四元组O(U-L+1)，不能把截断/正态近似默认为同一精确目标；极值、长支持及零信息分别记录。

**明确的NB失效反例。** 四格相互独立，NB形状r=1（几何）且均值矩阵`[[1,2],[3,6]]`。均值交叉比为1，Poisson条件模型预测在各行列和均为1时两可行表等概率。几何概率中的`q=mu/(1+mu)`为`[[1/2,2/3],[3/4,6/7]]`，对角表/反角表概率比为`(1/2*6/7)/(2/3*3/4)=6/7`，非1。一般NB方差不能沿用精确消除；共同随机乘性因子若在条件化前被积分掉也必须重新推导，不能仅增加dispersion head便宣称修复。

**复合依赖。** 多个四元组共享同一计数；损失和是复合条件似然，不是各四格独立的联合似然。正确四格模型下，各条件score期望为0，但共享细胞/患者使方差相关；四元组数不增加患者数，不得直接用累计Hessian逆报告患者置信区间。数据依赖筛选只允许预定义索引或仅依赖已条件化边际/图像的规则；若用a的符号或模型残差挑四元组会偏置条件score。

固定边际(1,1)、delta=0的两表等概率；若只保留观测对角表，条件估计会偏向delta→∞。本原型因此只接受预定或图像几何+固定基因图的设计声明，不实现RNA内部值自适应选择。技术捕获仍会改变边际分布、信息量和训练效率；不能由条件nuisance消除声称“改变深度后训练参数/性能不变”。

## 4. 任务修改：可识别的关系覆盖与受保护交互场

### 4.1 一个兼容的神经场，避免每个四元组自由输出

冻结或按单独预算训练病理编码器，局部表示z_i及允许的整片上下文C输入关系adapter：`U_i=f_theta(z_i,C)`；基因表示经`V_g=v_eta(e_g)`，最小实现`H_ig=U_i^T V_g`。这是低秩/双线性直接参数化，不是新模块；更强非线性解码器只能在同容量机会下另比。基因embedding、context本身已有先例。[HistoGPA既有审计](theory_n1_b04.md)

所有delta从同一H作双差分产生，故跨基因和跨spots的关系相容。局部图由图像/物理位置定义，不能用目标RNA选择邻居。跨组织空隙不为保证连通而强连，组件间缺失关系单独标识。仅把自由edge输出投影成H仍是已知图势/低秩操作，不是本范式的贡献来源。

### 4.2 空间图×基因图的覆盖作为可审计训练对象

令空间有向关联矩阵为B_s，基因比较图为B_g，训练完整Cartesian集合`Q=E_s×E_g`，目标为`D(H)=B_s H B_g^T`。取向按ID/物理规则冻结；反转任一边会反转delta及对应四格，对损失无影响。

**标准线性代数条件命题。** 若空间、基因图分别连通并覆盖完整Cartesian集合，则`ker D={r 1^T+1 c^T}`，`rank D=(n-1)(G-1)`。证明：关联矩阵秩分别n−1与G−1，Kronecker积秩为乘积；行列加性子空间维n+G−1且包含于核，维数相等。若组件数为c_s,c_g，则rank为`(n-c_s)(G-c_g)`，额外不识别方向保留。这是图与张量代数，不构成新的ST识别定理。

两棵树只需`(n-1)(G-1)`种四元组，少于全部`O(n²G²)`，但树的条件数/长路径误差可很差。有限计数下很多quad的Var(T)=0，实际信息矩阵`D^T diag(Var(T)) D`会退化：**几何图连通不等于计数支持足够，不等于神经参数可识别，也不等于跨患者迁移。** 大模型不构造稠密矩阵；稀疏matvec/小图显式秩只作诊断。

独立审查补充：断连空间组件存在额外component×gene自由度。例如组件A的两gene均值[1,1]、B为[2,1]且各组件内部恒定，则已监督内部delta均为0，组件间比例差仍不可识别。当前`r_i+c_g`head不能覆盖该额外自由度。**断连设计仅发布条件关系；点读出先限定空间图与基因图均连通，再审实际计数信息秩。** 本批不强连组织空隙，也不临时增加component-aware head挽救结论。

拟研究的任务修改是：以预定局部空间图、覆盖的基因比较图和真实计数信息缺口共同规定“哪些关系受到监督”，在相同quad预算下比较覆盖设计与任意随机抽样，保留稀有区域/基因信息缺失图；不把低信息位置删掉后只汇报余下好结果。图设计/采样方法若只是现有最优设计的直接应用，应据实归类。其实质价值须表现为新增可迁移关系或更可靠的失败定位，而非单纯增加边数。

### 4.3 点表达head不能偷恢复消去的信息

关系参数theta/eta只接收患者等权复合条件目标梯度。绝对表达分支phi可学习`log mu_hat = stopgrad(H_tilde)+r_phi(z_i,C)+c_phi(C,g)`，仅使用训练RNA监督和部署图像；r/c表示需另预测的水平，不能读新患者边际。规范中不能把这部分叫已辨识的技术因子。

H_tilde若需选数值规范，采用固定完整切片图像支持及固定基因权重的双中心化，或固定训练参考；这是选择同一等价类代表，不是恢复绝对真值。**禁止按当前推理mini-batch中心化**，否则point输出依赖分块；缓存完整图像支持的规范统计或使用固定参考。双差分本身无需规范选择。

冻结编码器时两分支可直接分离；若编码器被微调，所有绝对head梯度也须阻断回关系路径，否则“保护”不成立。单独训练、共享联合损失和PCGrad是必要直接对照；PCGrad只投影冲突梯度，并不保证没有行列项监督进入关系表示。[PCGrad §2.3–2.4](https://arxiv.org/html/2001.06782v3)

具体架构约束为`D(log mu_hat)=D(H_tilde)=D(H)`，因为附加row+column项被双差分精确消去；与无约束融合head的区别是点表达恢复不能破坏已学双对比。这个代数性质不保证所学双对比正确，也不恢复不可见的真实水平。完整片/固定gene支持改变时须重申规范；mini-batch不是完整支持。

这是一项可验证的梯度路由/估计对象设计，stop-gradient本身不新颖。若标准conditional网络加普通独立head已达同样行为和结果，停止独立架构贡献主张。即使关系预测成功，绝对head也可能在新捕获水平或无法由图像观察的生物变化下失败，两种结果分开报告。

## 5. 数学目标、接口及复杂度

训练关系目标拟为`L_rel=(1/P) sum_p [sum_(q in Q_p) w_q ell_q(delta_theta)/sum_q w_q]`；w和图结构在相应训练边界内固定。全零信息患者保留状态，不能作为“损失0学得好”；是否仍计平均分母须预注册，推荐报告有信息/无信息患者分层而不静默排除。若按边际/信息重采样，记录其估计目标，参数依赖权重不能悄悄进入梯度改变score。

point head用单独预定Poisson/NB/回归目标，损失模型是否成立单独检查；它的误差不允许回写theta。与直接联合训练相比，保护会丢失某些有用监督，是明确代价，不预设更优。

设计接口如下；其中拟合调度由主代理入口承担，本子任务实际实现的原语见§9：

```text
interaction_field(image_features, image_context, gene_features, support_spec) -> H
quad_log_odds(H, spot_edges, gene_edges) -> delta
conditional_quad_nll(delta, four_counts) -> nll, support_width, score, curvature
fit_relation(train_contract, fixed_graphs, counts, config) -> relation_parameters
fit_level(train_contract, frozen_relation, config) -> level_parameters
predict(image_features, image_context, fixed_gene_panel, support_spec)
    -> interaction_scores, requested_log_odds, optional_point_prediction
```

计数只进入fit/评价，不进入predict；未知患者、跨片quad、非整数负计数、重复四元组、来源/基因面板错配拒绝。请求点预测时同时返回其学习恢复状态，不能把关系不识别的行列自由度隐藏。测试图和计数支持诊断属于评价资料，不能适配已冻结模型。

编码器之外，低秩场成本约O(n d r+G d_g r+n G r)，field显存O(nG)；每次Q个精确四格损失成本O(sum_q support_width_q)，可分块/固定无偏抽样遍历图。n/G/r/Q和支持宽度是可测预算，当前不能给H800或RTX PRO 6000速度。禁止为省算力截断真值支持而继续称精确似然。

## 6. 七列迁移与最近竞争

|原问题/对象|原条件|本任务满足性|原生直接迁移行为|必须改变之处|拟议修改|可验证后果|
|---|---|---|---|---|---|---|
|Fisher条件列联表odds|独立抽样及固定边际；本稿独立Poisson推導|Poisson/共享乘性因子未实证；NB明确反例|固定四格条件log-linear回归|众多相关spots/genes需共享形态关系、支持审计与H&E部署|神经相容交互场+局部Cartesian覆盖+计数信息缺口|行列项不进入条件参数；零边际无信息；精确条件baseline已足够则停止|
|Poisson FE/行条件multinomial|正确均值模型；条件总和去共同规模|未知spot/基因两个维度因子并存|可先拟合row/col FE；单条件只去一个维度|未见患者/spot FE不能由RNA部署恢复；两维边际都要区分|双条件对象与分离level head|单条件受另一个规模项影响，double contrast不变；只在假设内成立|
|关联矩阵/Kronecker秩|固定图完整Cartesian、标准矩阵秩|物理组件/稀疏零边际可破坏有效支持|双差分线性算子与图覆盖|不能把图秩当神经可识别或泛化|报告有效计数信息覆盖，按相同quad预算比较设计|人工可明确缺失方向；真实误差与覆盖若无关系则机制解释弱|
|PCGrad多任务梯度路由|两任务凸/Lipschitz等定理；算法可用于更一般网络|深网络理论条件未证；仅作直接经验对照|仅投影冲突部分，非冲突绝对监督继续进入共享层|目标是保护指定关系对象而非平均任务损失|严格分支隔离并记录损失代价|绝对head一步更新不能改变H/delta；效果差则不强推保护|
|GenAR 2025v1/2026发表元数据|计数token、基因层级、图像/位置融合；经验验证|同属H&E→spot counts，训练信息需配平|coarse-to-fine基因组自回归、teacher forcing|计数模型不等于消除两维水平；其v1与2026最终损失需版本核实|同表示直接count decoder对照，不能称首个count/gene-dependence方法|若计数建模本身已消除错误，条件框架无剩余收益|

GenAR v1正文读到§3–4：基因层级从训练表达聚类、推理使用自身前层预测；选单片作各队列test，患者独立性不可由单片名称推出；PCC-10/50按预测相关性排序。2026官方仓库声明MIT、UNI另需取得，未固定code commit/执行。原期刊全文403；搜索索引呈现与v1不同的末层loss，**本批未读最终正文，不把版本差异写成已复核实现变化**。[v1](https://arxiv.org/html/2510.04315v1)、[官方仓库](https://github.com/oyjr/genar)

Morpho-FM、STAG、GHIST+仅在本批增量搜索定位，Morpho-FM正文403；不从片段归纳其全部机制，更不能声称它们没有条件模型。gnm作者包overview定位成功但预算内返回仅元数据，故不冒称已审查其行列关联模型；这是必须补齐的直接竞争来源缺口。

## 7. 决定性对照与否证顺序

1. **精确计算层**：有限表枚举核logZ/score/Hessian，零边际；四格/基因/spot置换；行列加性项保持delta；完整图核rank与缺边反例；NB几何反例。仅支持实现/代数，不证明生物假设。
2. **最强廉价替代**：同H&E encoder/decoder分别训练原始Poisson/NB、row+column FE、单条件multinomial、双条件log-linear/同网络复合似然、log1p双中心/CLR；未见FE只用于训练nuisance建模，推理不能读其RNA。比较同对象的log odds，不以改变终点制造收益。
3. **架构必要性**：随机同预算quad vs Cartesian覆盖；自由quad decoder vs兼容H；完全分头、共享联合、PCGrad vs严格关系保护。没有独立收益就把它们归为实现选择，不累加“多个创新”。
4. **真实缺陷层**：跨患者强基线的局部相对关系错误是否仍存在；因子混合是否可解释。比较原始计数与必要非Poisson模型的失配诊断；对相邻计数/区域误配、低计数/稀有组和不同gene panel报告失败。
5. **反向科学用途**：真实患者的全局基因激活或全局RNA量若是所需对象，消去行列项会丢失它；不得将其当技术噪声。这时只能收缩为相对关系工具，或停止当前机制而保持N1原问题。
6. **效用层**：double-contrast改善是否改变预定区域对比/程序定位，同时给point head的绝对/单基因误差。若只在Poisson半模拟或高表达特选genes成立、不比标准条件网络好，停止扩大；不能把“conditional形式正确”当Nature Methods实证。

潜在实质贡献须来自在特定观测/部署限制下，关系对象、训练覆盖和推理分支共同带来的可复验能力；当前只是候选。最需要独立核查的是既有条件列联表/深count模型是否已经提供等价完整解法，以及真实计数的非Poisson性是否使该方向没有实际优势。

## 8. 检索边界和记录

检索为两批7条完整查询，无原生日期/domain过滤，人工截止2026-09-19；不是穷尽。16直接读取包括5次失败/验证页以及仅元数据可见的读取，不能写成16篇全文。7个tool批响应保存在work/b06_n1，逐操作见search_b06_n1.jsonl；新增/升级文献建议见extractions/mechanism_n1_b06.json。无新论文PDF本地下载或额外网络读取。来源技术文档与研究论文分开，未复制第三方源码。

## 9. 已实现的计算原型与验收边界

`src/n1_conditional_field.py`实现`ConditionalInteractionField(feature_dim,context_dim,gene_ids,rank,hidden_dim)`，使用可学习固定panel基因embedding、关系MLP、独立spot/全片gene水平head；没有下载或包含病理encoder。forward只收冻结features、image context和完整支持声明，返回`conditional_interaction`与`empirical_log_mean`等明确对象。`relation_parameters/level_parameters`分开优化器；所有输入features/context被detach，原型不允许隐藏的共享encoder梯度路径。

原语为`quad_log_odds`、`conditional_quad_nll`、`conditional_composite_loss`、`point_poisson_loss`、`cartesian_quads`和小图`contrast_design_rank`。精确支持超出预定长度/总预算（包括实际padding内存）即拒绝，不截断。似然用相邻Fisher权重递推并以观测表锚定相对log权重，避免直接减去巨大`a*delta`产生负NLL；不是把负值裁零。零信息表保留为0贡献，并按全患者固定归一化报告信息丢失。

行为测试先因缺模块失败；首次14项通过。数值复查发现极端有限delta=1000时，直接logZ减法产生约−8.3e−13至−2.0e−8负NLL；新增测试先失败，改为相对权重递推后**15项通过（3.153秒测试时间）**。覆盖gradcheck、两表闭式概率、换向、nuisance模型分布恒等、图秩、双差分保持、point梯度隔离及单步更新、来源/设计声明、患者等权、零信息、预算和NB反例。完整记录在work/b06_n1/implementation_notes.md；这些均为人工计算夹具，不支持真实性能或方法新颖性。
