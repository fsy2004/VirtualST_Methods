# N1/N3最小方法规范 v0.1

2026-09-19；B05/D018；对应 `src/n1_relations.py`、`src/n3_reporting.py`、`src/method_contract.py`。这是原生基线及计算行为原型的规范，尚非最终方法锁定。N1/N3分别服务用户已选问题，不自动融合成一个算法。**真实缺陷大小、跨患者性能、机制收益、真实数据校准与原创性均未验证。**

## 1. 共用对象与信息契约

- 观测单位为来源可追溯的spot/原子测量支持；外层统计单位为源患者。Y表示指定assay、匹配尺度和预处理下的实测表达/程序值，不等同无误差的生物状态。
- H&E-only部署输入为图像特征、允许的图像上下文及物理坐标；目标RNA、其均值、其导出的组成/区室标签均不能进入预测。是否允许整张目标图像须由实验协议声明。
- 基因/程序、表达变换、特征拟合、参考、pair、条件分组、支持判定、区域层级与阈值的学习边界各自登记；每个内层fold重新构造相应契约。数值API不会自动执行这些流程。
- 当前代码默认参数只是调用默认值；人工夹具阈值只是行为检查，均不是已冻结科学终点或调参机会。科学配置须另行登记后才可用于真实数据。

`audit_contract(contract)`要求非空`records`与`artifacts`及`prediction_artifact`。每条record有`record_id/source_accession/source_patient/source_group/section_id/identity_evidence/role`。`source_group`必须是已审计、跨accession归并的患者键，不能用切片ID补未知患者。同一源患者、切片映射不能冲突；同一group不能跨`train/selection/calibration/development_test/sealed_confirmation`角色。

每个artifact声明`artifact_id/kind/fit_record_ids/dependencies/inference_inputs`。`train_fit/selection_fit/calibration_fit`只能列对应角色的拟合记录；`fixed_rule/external`不能隐瞒本地拟合。外部模型登记版本及预训练重叠三态：确认无重叠、确认重叠、未知。依赖不存在、形成环、预测器隐含依赖校准资料均拒绝；校准根必须明确依赖实际预测器。

`fit_row_groups(contract, artifact_id, row_record_ids)`在fit前核对实际行的声明记录集合与artifact拟合记录一致，并返回逐行`source_group`；重复record可表示同片多个spots。调用者仍须证明ID与实际数组对齐，不能给来源不明的数组贴上合规ID。

B05独立审查后，契约显式拒绝NA/N/A/UNK/?等常见未知身份标记，以及同accession+section用不同record_id重复登记；不同spot行引用同一已登记record仍允许。跨accession别名需要原始来源映射，不能单靠此字符串检查识别。

`validate_inference_payload(payload)`要求`image_features`，只允许另有`coordinates_um/image_context/record_ids/section_ids`，额外字段直接报错；这是键契约，数值形状由各API验证。**上述检查只验证所提交声明的一致性，不证明患者真实独立、图像特征未藏RNA、物理配准正确或预训练干净；声明不能替代原始来源审计。** 未知患者保留在来源manifest，但不能进入当前可运行fold接口。

信息流：来源证据→患者角色/fold→训练独占变换与固定设计矩阵→N1预测器→仅图像的预测；N3固定报告规则接收预测，完整患者RNA仅在独立评估/校准接口计算损失。最终确认资料不进入以上开发步骤。

## 2. N1：点预测、局部差异与条件关系诊断

**估计对象。** 给定固定局部/上下文设计矩阵X，学习共享点预测`f(X)`；同片pair的差异为`f(X_i)-f(X_j)`。点水平与局部差异分别评估。pair增多不增加独立患者；本原型不输出独立的自由pair预测，因此差异与点预测一致。

**接口。** `fit_patient_ridge(X, y, patient_ids, *, alpha=1, gamma=1, relation=None, moment_strength=0)`返回`LinearModel`。X为N×D有限数值矩阵，y为N或N×G；患者ID不能为空/未知。`model.predict(X)`只收同维度特征，不收y、患者RNA均值或患者标签。训练输入复制使用，不原地修改。

令`r_pi=y_pi-a-X_pi beta`，`rbar_p`为患者内平均残差。逐输出的目标为：

`mean_p mean_i[(r_pi-rbar_p)^2] + gamma mean_p[rbar_p^2] + alpha ||beta||² + eta mean_(p,b,q)[m_pbq²]`。

前两项各等权患者，患者内等权spots。`gamma=1`是等患者ridge；`gamma=0`是within；其余非负gamma是患者均值anchor目标。它们是已知直接基线，未验证原anchor的外生线性SEM/shift条件，不能套用其稳健保证。整个患者经验分布等比例复制不改变目标；选择性重复部分spots会改变经验分布，不享有此性质。

截距一律用等患者训练均值恢复`a=mean_p(ybar_p)-mean_p(Xbar_p) beta`。within目标本身不识别水平，`within_level_unidentified=True`明确此状态，恢复只是训练全局约定。该标志为False也不证明未来患者截距可识别；秩不足时数值求解给最小范数解，不补充生物信息。

`RelationSpec(pairs, section_ids, condition_ids, psi, support_mask, pair_weights=None)`由调用者预先固定。pairs为M×2整数索引，只能同患者同片；自pair、越界、重复及反向重复拒绝。psi为M×Q，支持mask须显式布尔，权重须正且有限。每个保留条件须在全部输入患者有支持，且至少两患者；零/不共同支持拒绝。物理局部性及真正共同形态支持仍需独立证据。

`conditional_relation_moments(residual, patient_ids, relation)`给出患者×条件的键、pair计数及`m_pbq=weighted_mean[psi_q(i,j)(r_i-r_j)]`；权重在各患者条件内归一化。输出是诊断矩，不是置信区间或真实细胞状态。pair方向在协议中固定：反转pair并反转反对称psi（如`X_i-X_j`）保持矩不变；psi=1依赖取向，不能解释为方向无关的物理关系。

**本轮否定的具体创新主张。** 固定X、pair、psi和支持后，存在固定矩阵A使`m=A(y-X beta)`。将`sqrt(eta/n_m) AX`和`sqrt(eta/n_m) Ay`堆入最小二乘恰得上述罚项。因此它只是广义二次直接基线，停止把这个固定矩罚项本身称为新算法；N1的局部关系问题仍保留。全pair可分离平方损失也等价中心化MSE，已有[PADRE分析](https://wenhao-gao.github.io/assets/publications/2021_PADRE_JCIM/paper.pdf)。

均值anchor看不到均衡正负X中的患者斜率异质性；人工构造例中简单可观察`X×C`交互即可恢复关系。两点只是反证路径：新机制必须超出相同信息/容量的within、context及直接稳健学习，不能靠该构造例声称必要性。[N1原文迁移表](../literature/theory_n1_b04.md)

## 3. N3：完整患者的区域效应报告

**估计对象。** 一次调用处理一位患者、一个预先固定标量表达/程序。原子支持a须互不重叠且具正有限面积`w_a`。区域`R`的测量量为`mu(R)=sum_a(w_a Y_a)/sum_a(w_a)`；比较`c=(A,B)`的效应为`Delta_c=mu(A)-mu(B)`，A与B不重叠。支持和尺度改变会改变估计对象。

**结构与生成接口。** `Region(region_id, atom_ids, parent_id=None)`、`Comparison(comparison_id,target_id,reference_id)`描述显式支持/参照。层级须为显式嵌套：子支持严格包含于父支持；无父子关系的节点不能重叠。重命名或反转同一比较也按重复拒绝。

`ReportPolicy(policy_id, ordered_comparison_ids, min_abs_predicted_effect=0, reject_all=False, max_region_area=None)`固定比较访问顺序、效应分数阈值与可选面积上限。`None`明确表示无面积上限。**当前只有面积约束，无坐标、物理直径、形状、连通性、配准或稀有区域约束；不能把面积换算成直径或宣称完整分辨率控制。**

`generate_report(predicted_values, atom_areas, regions, comparisons, policy, *, tau, area_unit)`不接收实测表达。区域预测值按面积加权；仅当`abs(predicted_delta)>max(tau,threshold)`才候选报告，等号拒绝。预测幅度只是简单选择分数，未被解释为概率或校准置信度。

固定贪心顺序保留相互不重叠的不同节点；完全共享同一节点/参照可以重复引用，但父子节点不能共存。面积上限作用于目标与参照两侧。合并区域须按其自身支持和明确参照重新计算差异，不复制子区真值。该实现是固定比较/拒绝/粗化基线，不是学习到的最优区域合并算法。

**评价接口与错误。** `evaluate_report(report, true_values)`才读取完整且相同原子支持上的实测值。报告方向d∈{−1,+1}主张`d*Delta>tau`，tau≥0；错误为`d*measured_delta<=tau`，包括同方向但未达到效应门槛及等号。当前不估计测量噪声造成的真值不确定性，也不把这种参照错误称为真实生物错误。

每患者`FDP=false_claims/max(1,n_claims)`，空报告定义为0。效用另列目标面积并集、目标与参照支持面积并集、目标面积/完整支持面积、最大目标区域面积和按目标面积加权的平均区域面积。共享参照不重复累加；空报告效用0。这些面积摘要不等于生物有用性或完整空间分辨率。

多基因/程序必须预先合成一个完整患者报告及损失，或者明确不同风险家族和多重性；不能把每程序、每片或每spot当独立校准患者。当前API一次单标量，尚未实现跨程序合并。

## 4. N3原生LTT与保证边界

`calibrate_ltt(losses, *, patient_ids, strategy_ids, preregistered_strategy_ids, strategy_rank, alpha, delta, patients_iid, policies_fixed_before_calibration, calibration_disjoint_from_training)`接收完整K×M矩阵。每行一个独立源患者，每列一个校准前固定策略，每值为[0,1]患者损失。矩阵不得缺失，不得删去失败策略；策略家族及排序需完整匹配预登记。

对`H_j: R_j>alpha`，其中`R_j=E_new_patient[FDP_j]`，采用保守Hoeffding p值：

`p_j=exp(-2 K max(alpha-mean_patient_loss_j,0)^2)`；所有M列以Bonferroni阈值`delta/M`检验（实现比较log值）。返回全部通过策略及预定排序中的首个通过者；无通过者时`selected_strategy_id=None`。

条件于独立训练及固定策略家族，若校准与新患者iid、损失有界且对象固定，则校准抽样以至少`1-delta`的概率使**全部返回策略的新患者期望FDP≤alpha**。允许在这个集合中按预定顺序选择；它不是每位患者FDP上界、spot区间覆盖或任意来源/条件分布迁移保证。患者内spots可相关，因为整患者损失才是独立校准单位。[LTT原文](https://arxiv.org/html/2110.01052v5)

三个布尔声明仅表达所需假设，不能证明iid或独立拟合；须由来源、角色和实际数据使用审计支持。若目标患者分布改变或策略利用校准标签自适应重构，本保证不能直接引用。

无通过策略时可分析性全拒绝，FDP及效用均为0，不称为校准发现。即使固定全拒绝列的经验损失全0，代码也按完整家族测试，不把有限样本零损失自动当保证。人工K=8、alpha=.1、delta=.05、M=1及全0损失给p≈.852，不能认证；这是当前保守构造的界限，不是其他方法都需要更多患者的证明。

此代码为自行透明实现的Hoeffding–Bonferroni直接基线，未复现LTT更紧的HB实现/论文结果；HCP、SCIP及2026非单调CRC尚未实现。不能以该保守基线缺乏非空输出证明N3新机制必要性。[N3迁移与条件表](../literature/theory_n3_b04.md)

## 5. 比较、失败标准及未完成边界

|对象|本轮可执行直接基线|还须公平比较/当前未实现|停止或收缩条件|
|---|---|---|---|
|N1局部关系|等患者ridge、within、均值anchor、显式context设计、固定条件矩二次目标|within-between、正则匹配DRO、PCC及HistoGPA/CPNN/SEAL，按合法资源及信息预算分层|强表示/简单context已解释收益，或仅水平变好而局部对象未改善；停止相应新机制主张|
|N3空间报告|固定比较/粗化/阈值拒绝、面积上限、Hoeffding–Bonferroni LTT|相同支持尺度的固定粗区、较紧原生风险控制、适用HCP/SCIP及后续任务机制|同风险/信息/搜索机会/尺度下简单法足够，或只能全拒绝且无用途；停止复杂报告层扩展|

粗化改变目标区域及其真值，须与从起点就用同粗尺度的基线配平；不能把父区域结论填充为子区域正确，不能仅凭相同最大面积宣称分辨率已配平。逐尺度保留风险、效用及稀有区域失败，不合成任意总分。

计算验收仅支持输入边界、既有代数与实现一致：N1 pair恒等式/anchor盲点/增广目标/方向检查；N3严格效应门槛/并集面积/层级非重复/非单调FDP/策略多重性；共用声明来源与角色约束。真实患者的缺陷、方法收益、稳定性、可用报告、预训练污染敏感性及独立确认仍未运行。后续真实实验由预注册协议规定队列、拟合预算、参数机会、否证和停止标准。
