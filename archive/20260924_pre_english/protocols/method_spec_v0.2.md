# N1/N3 方法规范与实施证据链 v0.2

2026-09-19，D020/B06_METHOD。当前方法设计入口，替代 v0.1 的候选机制部分；v0.1 的直接基线和历史结果保留。两条路线分别验证，不预设融合或同一论文。本文是可反驳设计，真实缺陷、方法优越性及原创性均未由本项目数据证实。

## 1. 问题与暂定贡献的层次

|路线|有后果的问题及证据状态|当前机制|已有部分|必须新增的能力与停止条件|
|---|---|---|---|---|
|N1 条件交互场|新患者局部基因关系失真会改变区域比较；作者结果与理论反例提供线索，强表示之后的独立患者实证仍缺|计数条件似然定义关系对象，空间图×基因图覆盖训练；点表达恢复被限制为不改变关系的行列水平|Fisher 条件分布、log-linear/FE、低秩场、stop-gradient、Kronecker 秩均已有|在相同图像/参数/quad预算下，超越直接条件网络或正确 count/context 基线；若只是已知条件网络的实现组合，撤回架构创新主张|
|N3 共享参照的决策预算|平均误差可掩盖一位患者的错误区域集中，粗化还可改变所称真值；真实共享参照错误集中尚未确认|校准实际错误集合的最小制造代价；共享参照将最坏 k 个错误问题化为一维分段二次精确 oracle|split conformal、joint excursion、椭球校准、robust predict-then-optimize 均已有|固定原子含义/风险/信息预算下，比完整残差预算、独立决策代价、生成式原生报告保留更多有用原子；若同样效果来自简单 score，则停止复杂机制|

当前判断：N3 的任务目标到推断算法的差异更具体；N1 的直接条件模型等价风险更高。这个判断决定优先审查什么，不替代真实比较，也不撤销用户已选的任何方向。第三方向本批不晋级：图梯度到势场重建与 PoissonNet/NJF 接近，且由 Y 差分产生的边本来就无环流，无法靠 curl 识别保守测量噪声。旧 A1–A3 继续冻结。

完整七列迁移与逐段原文锚点见 [N1](../literature/mechanism_n1_b06.md)、[N3](../literature/mechanism_n3_b06.md)、[竞争审查](../literature/competition_b06.md)。条件计数、梯度约束和联合决策是迁移对象；不以网络名称或模块数量计创新。

## 2. N1：关系、水平与训练梯度分开

同一患者、同一切片内假设独立 Poisson，log μ_ig=u_i+v_pg+H_θ(X)_ig。行/列项可能包含真实生物变化；没有纯技术解释。四格 a=Y_ig,b=Y_ik,c=Y_jg,d=Y_jk，固定行列边际后，T=a 的分布正比 C(C1,T)C(N−C1,R1−T)exp(Tδ)，δ=H_ig−H_ik−H_jg+H_jk。精确 logZ 给 score=E[T]−a、curvature=Var(T)。这是标准 Fisher 非中心超几何条件分布，[官方定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nchypergeom_fisher.html)。重叠四格仅构成复合似然；累计四格不增加患者样本量。

**结构。** 固定 H&E 表示 z_i、整片图像 context C，关系 adapter 输出 U_i，学习基因表 V_g，H=UVᵀ。由同一 H 导出全部四格关系；预定空间图 B_s 和基因图 B_g 定义 D(H)=B_s H B_gᵀ。完整 Cartesian 设计和两个连通图下，rank(D)=(n−1)(G−1)，核是行列加性场。有限计数还需要非零 Fisher 信息，几何秩不等于统计可识别或迁移保证。

**点值。** 完整固定切片支持上的双中心规范 Q(H)，输出 log μhat=stopgrad(Q(H))+a_φ(z_i,C)+b_φ(C,g)。因为 D(a1ᵀ+1bᵀ)=0，D(log μhat)=D(H)。关系参数只由条件损失更新；水平参数只由点损失更新；编码器当前冻结，特征 detach。共享可训练编码器若接收点梯度会破坏保护，必须重新设计并验证。固定完整支持的规范/上下文不能在推理分块内重算；支持声明不等于来源真实，需 manifest 绑定。独立审查补充：断连图存在额外 component×gene 自由度，当前行列head不完整；断连支持仅发布关系，不能强连组织空隙来取得点预测资格。点head也不能修正 H 自身交互偏差，这是必须量化的保护代价。

**训练。** 每患者先平均其预定四格，再对患者等权；零信息患者保留并单列，不解释为拟合优秀。两独立 optimizer 依次优化关系/水平；不以调节联合权重改变关系目标。损失模型仅在原始非负整数 counts 上合法。禁止 pseudocount、按四格内部 RNA 符号挑样、截断支持后称精确；支持超预算显式失败。取样图和基因集合仅在对应训练边界建立。

**反证。** NB 独立几何均值矩阵 [[1,2],[3,6]] 虽 OR=1，条件 margins=(1,1) 时对角概率6/13而非1/2；一般 overdispersion 破坏精确消除。全患者基因激活与全 spot RNA 量会被关系对象消去，图像无信息时不能恢复。以这些失败为实质适用范围，不能通过加 dispersion head 自动恢复旧证明。

**更强廉价替代（本批解析新增）。** A=Y_ig Y_jk，B=Y_ik Y_jg，使用 ℓ=A exp(−δ/2)+B exp(δ/2)。条件于图像，若两个 cross-cell covariance 为0且两个均值乘积正有限，期望损失唯一最小值为 δ=log(E[A]/E[B])，独立NB也成立；代码见 n1_product_moment.py。它是简单 quasi-loss 对照，不冒领新理论；行列规模仍改变各输入的损失权重、任意相关噪声不适用，零乘积边界不识别。禁止未经推导除以观测 A+B：A恒1、B以相同概率取0或3时，原目标log(2/3)，这种归一化却变log(5/3)，方向翻转。Fisher机制必须与该对照比较，不能靠未处理的NB弱点制造方法机会。

**成本。** 场 O(nGr) 运算与 O(nG) 存储，Q 个四格精确损失 O(Σ support_width)。实现设置支持宽度/总枚举上限。图完整性及信息诊断的小矩阵可以显式算秩，大规模版本需稀疏算子，不把小图行为当服务器可扩展性证明。

## 3. N3：固定语义的错误集合与报告

一个冻结基因/程序，等面积非重叠原子，一份图像预定的共享参照；Δ_i=Y_i−μ_R，m_i=d_i Δhat_i−τ>0，d_i∈{−1,+1}。错判是 d_iΔ_i≤τ，包括同号但未达到效应门槛。初版每患者一个固定规则选出的 episode，候选≤24；不是全片所有 spots。原子、程序、参照和 episode 不能按目标 RNA 的表现选择。若未来每患者多 episode，必须聚合患者 score 或预定多重控制，不能把 episode 当独立患者。

**几何学习。** 固定预测器产生训练独立的 H&E 预测，再用训练边界内留出/交叉拟合的错误 mask 学习正 scales σ_i,σ_R。一因子 probit 的 Gauss–Hermite 积分只提供可微形状学习；scale 不是已校准的生物标准差。必须先固定预测器与几何，才打开独立 calibration 标签；校准后不能再调模型/面板/τ/score。

**Score。** I_X(E)=min_t[t²/σ_R²+Σ_{i∈E}[m_i−d_i t]_+²/σ_i²]。它只制造 E 中的错判，不要求复原表达幅度或要求其他原子正确；因此方向正确但幅度误差大的点不额外消耗决策预算。Gaussian 真模型不是排序覆盖的必要条件，但几何失配会令报告无用。

**校准和选择。** K 个完整交换患者，q 为 I(E_true) 的第 ceil((K+1)(1−α)) 顺序统计量；超过 K 则 q=∞。对任何报告原子集合 S，k=floor(η|S|)+1，J_k(S)=min_t[t²/σ_R²+S 内 k 个最小 hinge² 代价之和]。仅 J_k(S)>q 可通过。I 对包含单调，预算事件 I(E_true)≤q 上不可能有 k 个报告错误；于是 P(FDP_atom>η)≤α，E[FDP_atom]≤η+(1−η)α。该概率对校准集与新患者联合边际成立，不是给每患者或任意 shift 的保证，也不是 B05 LTT 的条件 PAC 期望风险界。

**精确推断。** 正 hinge 的线性排序在断点区间内固定；枚举 hinge 与直线交点，区间内求二次式顶点/端点。naive O(n³ log n)；使用 Fraction 将给定浮点几何视为精确有理输入，所有证书比较精确。参考 scale 严格正，不等面积、超24、非正候选 margin 均拒绝。任何未来近似必须给安全界或撤回精确认证，不靠 float 容差替代理论。

**区域显示。** 当前选择器对每个被保留且互不重叠的区域分别核证 J；同一预算事件上各区域 FDP≤η，因此其并集加权平均也≤η。其他未经核证的任意子区域没有自动保证。区域可压缩为相同原子集合，必须展开计错，不能用区域均值洗掉叶子错误。全拒绝 FDP=0、效用=0，禁止仅汇报风险。

**最强简对照与有限代数结论。** v_i=m_i²/(σ_i²+σ_R²)，以 I_max(E)=max_wrong v_i 或 I_sum(E)=Σ_wrong v_i 校准，同样可使用第k小/前k和 oracle，无需假定错误独立。实现将 score_family 与预算及求解器绑定，不能混用 q。完整残差 R(e)=min_t[t²/σ_R²+Σ_all(e_i+t)²/σ_i²]，实际错误上有 I(E)≤R(e)；同一冻结geometry/完整域/校准样本/排序索引给 q_sem≤q_res，所以使用同一J的可认证集合族包含完整残差方案。只是可行族支配，不保证任意贪心输出效用单调，不适用于分别训练不同geometry，也不是新覆盖定理。

## 4. 真数据最小否证与扩展顺序

下列是修订后的科学设计，尚未运行。原 pilot v0.1 的来源/配准/编码器审计继续有效，其旧单基因差分/期望 FDP 终点作为历史及辅助结果，不把它们悄悄换名成本版 double contrast/tail purity。真实运行前补齐数值冻结字段。当前不以“要先找到所有数据”延迟机制设计。

|层|预定问题与主要比较|进入/退出及失败|
|---|---|---|
|R0 可测性与缺陷|来源独立的少量开发患者：强 context/count 模型局部双差分错误；N3 同参照错误集中及原子报告有无实际用途|物理支持/配准与 RNA 测量误差闭合；缺陷只来自弱表示/错配则先纠错。无法从图像获取所需信息则缩小主张|
|R1 最小机制否证|N1 相同网络双条件直接迁移 vs 保护恢复/覆盖设计；N3 相同 point 与 geometry 的 residual score vs semantic score，固定/独立 scales 对照|一次冻结配置，逐患者原子/关系与效用结果；收益被简单替代完全解释则停止该机制，不扩大搜索|
|R2 多来源开发|不同来源患者嵌套评估；按任务加入 HistoGPA/SEAL/GenAR、STFlow 等已核代码的强竞品；用正交或高分辨测量支撑匹配的生物用途|患者/组织块去重、额外标签/参考/预训练信息与调参次数配平；真实独立性不足不靠 spot 数补足|
|R3 锁定确认|确定最终主线后冻结模型、全部拟合预处理、panels、参考、阈值、终点、排除、统计、运行次数，再开独立确认数据|按预定全部分析执行；改法后确认资料立即降级并保存失败，寻找新确认来源|
|R4 稿件与复现|主张逐项绑定数据/配置/代码/患者输出/图表与限制；独立审查、复现入口和环境|无证据项标缺失；不以讨论代替实验，不公开发布/投稿直至另授权|

**具体配平矩阵。** N1 必有均值/ridge、Poisson/NB、row/col FE、单条件 multinomial、同网络双条件、log1p 双中心及已实现的 cross-product moment；网络规模与 encoder 相同。自由 quartet/相容场、同预算随机/Cartesian、完全分头/联合/PCGrad/严格保护分别只回答自己的机制问题。N3 必有全拒绝、独立 threshold、B05原生LTT（单独保证）、完整 residual-score、marginal_max/sum、固定几何 semantic、对角/一因子 probit、可取得的 STFlow+同校准和同原子 excursion；不让新方法独享 calibration 或额外 reference 标签。尚未实现的竞品不能列为已胜过。

**统计。** N1必须先区分均值double-logcontrast与Poisson工作条件分布：Fisher held-out NLL只评后者，不能独自判断NB敏感性下前者谁更正确。上述NB反例真实均值δ=0，但全1 margins的条件NLL最优log(6/7)，会惩罚均值目标正确的准矩方案。若采用均值关系主张，可预定患者级留出乘积risk（其crosscov条件须审计）及可得独立重复/高分辨测量下的同尺度关系误差；若没有适当测量则不得把噪声计数log ratio当真值。R0按科学用途和测量契约明确主对象，R1前锁定主端点，不按有利结果择一。N3为固定η、α的患者FDP超标频率及合格原子面积/非空比例，并完整报期望FDP。具体测量尺度、τ、η、α、面板、主要基线和效应方向在真实标签评价前锁定。不同终点不可挑显著者。多个 genes/programs/亚群多重比较预定，探索结果另标；每患者内先聚合 seeds、spots/sections，外层患者配对效应和不确定性不以 seeds 增 n。

**压力与反证。** 低计数/零信息、稀有区域、染色/坏死/边界、配准扰动、同组成不同状态、reference 缺失/失配、跨平台/分辨率/机构/OOD 均按相关假设选择；不机械全做。图像配对置换针对图像信号，独立NB反例针对条件模型，完整支持重分块针对推理规范，参照扰动针对集中错判；composition 与伪标签不能当真实状态。预训练来源三态登记，未知不写干净。所有排除、尝试和负结果进入运行索引。

## 5. H800 / RTX PRO 6000 实施准备

用户拟租服务器承担后续证据链；当前未确定具体卡版本/显存、CPU/RAM、存储、CUDA、费用、账号和启动授权。本版代码硬件无关；不据型号臆造吞吐或推荐采购。不下载编码器/数据、不安装、不租赁、不启动远程训练。

实施顺序：先在目标机器只读 preflight 记录 runtime/device/memory；核已授权数据与权重 manifest；小批实测峰值显存、每患者/每 quad 支持吞吐、N3精确oracle CPU耗时；据此填总fit和walltime上限。N1神经前向可GPU加速，条件 loss 用float64且不默开AMP；N3神经head可GPU，Fraction oracle在CPU，换GPU不能解除其组合/患者数限制。

任务分为 feature extraction、N1 relation、N1 level、baseline fits、N3 geometry、calibration、evaluation。训练与 calibration 角色独立；冻结后 evaluation 不写模型。每次保存配置、seed、source/feature/split hashes、软件版本、开始/结束、失败原因、峰值显存、患者级结果；权重和原文件只登记位置/hash，不入 Git。缓存可重建，关键负结果和冻结材料必须保留。

**现有实施入口。** `from src.method_training import FeatureSection, fit_n1_sections, predict_n1_features, support_sha256`。每个FeatureSection包含record_id/section_id、features/context/counts、两套独立spot及gene顺序、spot_edges/gene_edges。contract沿用method_contract格式，每record另有complete_support、connected_design及由上述函数算出的有序support_sha256；实际来源证据必须另核。`fit_n1_sections(sections,contract,'model',max_steps=...,max_wall_seconds=...,seed=...,device='cpu'或'cuda')`只接受prediction_artifact对应的train_fit，全片float64，relation与level独立Adam。患者内按固定quad数/spot×gene数聚合，再患者等权；返回model/trace/steps_completed/status/support_audit。预算检查是协作式，活动张量操作可能超时；参数更新后非有限直接失败。`predict_n1_features`对新图像特征显式核完整支持、图连通和gene顺序，不接受RNA，断连撤下所有点/水平输出。CPU已测，CUDA、原WSI适配、磁盘特征loader和训练断点续跑尚未验证；本API不冒称全流程就绪。

下一批实现上限：最多两路线各一套真实特征适配及直接最强对照，最多60分钟本地代码/必要人工验证；不进行科学参数搜索。资源核查最多2关键词/8小型原站读取，不沿用本批剩余额度。数据/表示/测量闭合后先展开 R0/R1 运行清单，每方法最多3预定配置、1训练seed的 pilot 上限；实际总fit与墙时必须由患者split和实测成本算出再冻结。缺许可或资源时先完成独立代码和反例工作；任何大资源询问要一次形成大小/用途/许可/替代清单。

## 6. Nature Methods 与主张证据对照

本轮实际读取 [Content types](https://www.nature.com/nmeth/content) 与 [Reporting standards](https://www.nature.com/nature-portfolio/editorial-policies/reporting-standards)；aims与另一submission页访问失败并留日志，不能说全部作者要求已完整重核。Article 要求方法及充分验证的性质转成下面检查，不作总分或录用承诺。Registered Report 的适用范围不自动覆盖方法开发，项目预注册不等于选择该稿件类型。

|核心主张/预期图|必须有的证据|当前状态|
|重要性：Fig1真实患者失败与用途|强基线仍存在的独立患者错误、下游区域选择影响|待R0，不能用示意图代替|
|N1机制：Fig2关系/水平分离与覆盖|条件推导、NB/缺信息反例、梯度隔离、同网络直接迁移与计数失配分析|推导/代码行为层，真实收益待R1|
|N3机制：Fig2错误组合与精确oracle|事件包含证明、有理边界、小例穷举、同score预算与语义一致对照|推导/代码行为层，患者效用待R1|
|效能与范围：Fig3–4患者配对及压力|多独立来源、公平训练/推理信息、全部患者效应/资源、失败与敏感性|待R2，具体图数由证据决定|
|生物用途：Fig5或独立面板|匹配尺度实测ST误差审计；按主张获取原位/蛋白/盲病理等可得正交证据|待定，替代测量不充当已完成金标准|
|独立确认与复现|完整冻结manifest、一次预定确认、全部偏离、代码环境许可证和独立复跑|待R3/R4|

本规范的数学推导是有限条件下的设计依据；它不证明真实计数模型、独立患者交换性、新颖性或 Nature Methods 匹配已满足。最终论文优先一个经否证后仍成立的主问题；两方向当前分别准备实施。

## 7. B07实施接口补充（2026-09-19，D022/D023）

本节更新第5节“磁盘loader未验证”的实施状态；不改写B06历史快照或科学证据。已完成特征NPZ→配平fit→冻结校准→先保存预测再读评价标签→完成状态回读的人工集成。WSI/H&E编码、真实配准、真实资源/科学设计冻结、CUDA实跑、训练中途optimizer恢复仍未完成。

### 配平对象与入口

`src.n1_benchmark.run_n1_comparison`默认conditional、poisson、nb、product_moment、protected、joint。`fit_n1_mode`另支持product_protected；输入沿用FeatureSection与contract。公共field初始化完全一致；NB多G个dispersion；active与allocated参数分开报。点监督Poisson/NB/joint梯度可更新关系，protected只让关系目标更新关系。所有模式患者等权，患者内分别按固定quad数/spot×gene数聚合；学习率、seed、步数和墙时从固定配置读取，没有搜索器。未来公平调参须给不同尺度目标同等机会，不能把此一次配置称最强性能对照。

`src.n3_pipeline.N3Plan`声明mean-fit、geometry-fit、calibration、evaluation四路非空/不交的canonical患者集合；mean_model、program、episode_rule三SHA及tau/alpha/eta/feature_dim。mean模型不在此API内训练，其完整预处理/训练来源要由上游审计。`fit_geometry`仅用geometry患者标签；`calibrate_pipeline`固定同一geometry一次校准四族；`predict_episode`没有RNA参数；`evaluate_prediction`分开读取实测contrast。每族保证和四族择优后的保证不同，不许按calibration效用改主score。

四路role的简单split是首版可审计实现，不声称样本效率最优。一个患者一个预定episode，允许image-selected空episode并保留其0 score/FDP/效用及患者K。目标≤24个等面积原子、候选≤256、参照≤4096；超限拒绝，不能见标签后缩域。计划签名绑定这些计算限制及实现源码。参考支持不与目标重叠；数据源患者映射仍不能靠哈希自动证明。

### 文件格式和信息流

`src.feature_io.FeatureStore(manifest_path)`接受`schema=virtualst.features.v1`、`status=frozen`、`evidence_kind=artificial_behavior`或`real_development`。metadata包含data_root、单archive及累计compressed+uncompressed读取bytes上限、provenance（源版本/身份审计、encoder版本/hash/许可、物理尺度/预处理证据、pretraining_overlap、H&E/image_geometry输入声明）。真实开发还需license_verified和physical_scale_verified的审计声明。未知预训练重叠合法但不能写无污染。首次加载保存原bytes SHA及规范化内容签名，后续内存改动拒绝。

每个文件descriptor为相对data_root的path、bytes、sha256。路径不得越界/逃逸；NPZ只读且allow_pickle=False，检查ZIP/NPY声明大小与实际payload，拒绝object/复杂dtype/额外键，不解压到磁盘。Unicode ID数组必须有序且无占位/重复，不自动重排。数值数组当前支持有符号整型/浮点，训练数值API继续拒绝非整数count及非法范围；转换不得损失精度。

|任务文件|必需NPZ键|附加metadata|
|---|---|---|
|N1 features|features,context,spot_ids,gene_ids,spot_edges,gene_edges|contract所有record的complete_support、connected_design、有序support_sha256；sections的record_id|
|N1 labels|counts,spot_ids,gene_ids|仅prediction_artifact对应train_fit可加载训练标签；必须与feature顺序完全相同|
|N3 features|atom_ids,reference_atom_ids,atom_features,reference_features,predicted_contrasts,atom_areas；可选reference_weights|patient_id/episode_id/role、candidate及顺序、mean/program/episode_rule/contrast_transform hashes|
|N3 labels|atom_ids,observed_contrasts|program/episode_rule/contrast_transform hashes及reference_atom_ids先与feature元数据匹配，再打开文件|

N3 manifest还有patient_sources（canonical键→source_accession/source_patient/identity_evidence）与plan；数值对象不会从切片ID推断患者。contrast_transform的来源定义须包括程序、归一化、参照权重和单位；仅比对hash仍是声明一致性。`load_n1_inference`不触碰labels descriptor路径；`load_n3_role(...,include_labels=False)`只返回图像侧episode，开关必须是真布尔值。API不是阻止人在别处读标签的访问沙箱，研究运行索引仍不可省略。

`src.run_feature_experiment`接受`schema=virtualst.feature_run.v1`、frozen状态、manifest路径及SHA、evidence_kind、fit参数、max_run_wall_seconds；N1另需artifact_id，N3明确patients_exchangeable。真实开发另需固定protocol文件/hash、resource_authorization_evidence、predefined_endpoints。字段存在不代表授权/设计真实成立，运行前必须核实际来源。`experiments/R0_R1_draft/`留null并列具体缺口，不能执行科学fit。

输出只写新目录：配置/manifest snapshot、源码hash、文件访问清单、各目标trace/完成度、参数数、tensor-only权重、成功或失败状态。整体墙时为协作上限，已开始的文件/张量/oracle操作可能越界；剩余总预算传入fit，超时不能默增预算或当完整公平比较。评价前保存N3 predictions、完整pipeline metadata和checkpoint；之后才开评价labels。restore_n1/restore_n3核源码、完整snapshot、权重及校准metadata签名，N3重新算score quantile并恢复已预测episode锁。JSON显式编码Fraction/∞，torch.load使用weights_only=True、CPU回读。完成状态回读不等于训练中断后的optimizer续训。

固定人工文件配置/证据入口为`experiments/B07_behavior/`；真实实验仍按R0–R4及原假设账本推进。每次同配置必要重跑都记录原因，不按结果挑选最好run。
