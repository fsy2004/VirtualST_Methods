# B07 独立接口与对照审查

2026-09-19 UTC；范围：`src/n1_benchmark.py`、`src/n3_pipeline.py`、`src/feature_io.py`、对应新测试，以及其 `run_feature_experiment.py` 保存/恢复关联。只读实现、少量人工反例；未联网、未运行真实科学实验、未改实现文件。代码作者仍在本批完善接口，结论以记录的源hash和下面的修复状态为准。

## 实际发现与处理

### 已关闭：字符串开关会误读评价标签

原 `load_n3_role(..., include_labels='false')` 使用truthiness，将字符串当True，返回包含标签的三元组；access_log实际包含 `E0_features.npz` 和 `E0_labels.npz`。标签的program、episode_rule、contrast_transform和reference声明全部合法，所以这不是缺失metadata触发的异常。

实现者改为 `type(include_labels) is bool`，非法类型在读取任何数组前拒绝。新进程重跑同一反例后返回明确错误，access_log为空。正常推断路径不得靠调用者猜字符串是否表示假。

### 已关闭：可变内存manifest与旧来源hash脱离

原FeatureStore创建后，将r0的features descriptor换成r1 descriptor，`load_n1_inference(store,'r0')` 实际读了 `r1_features.npz`，而 `manifest_sha256` 仍是原manifest的hash。因spot/gene顺序及尺寸相同，其他检查不能识别这个源映射改动。

实现者在初始化保存规范化manifest签名，并在 `_n1_index`、`n3_plan`、`archive` 路径检查 `check_frozen`。独立新进程重跑后在读取前拒绝“loaded manifest changed”。该保护防止意外修改，不是对恶意重写所有hash的安全认证。

两项复现前后输出为 `work/b07_review/interfaces_before.json` / `interfaces_after.json`，固定反例脚本 `reproduce_interfaces.py`。审查未修改这些实现文件。

### 已回应：N3完整校准状态与CLI保存关联

新 `export_pipeline/restore_pipeline` 保存拟合签名、固定计划、source implementation hashes、校准患者score/各自budget与已预测episode锁；restore使用tensor-only state，并再次从保存的患者score核q。独立roundtrip定向测试通过，改同患者episode仍被拒绝。

初次CLI只存geometry权重、calibration和fit_config，缺少恢复完整fit seal的训练输入等信息；已通知主代理。随后静态核到CLI在打开evaluation labels前保存 `pipeline_before_labels.json`、`geometry.pt`、predictions和访问记录，`restore_n3`校验metadata文件hash、权重hash与source hashes并调用restore。此CLI接线修改仅静态审查，本审查没有另跑完整CLI实验；主代理负责集成运行。

**整份snapshot绑定已回应，静态复核关闭：** 初审restore_n3使用manifest_snapshot内plan而未核整份snapshot文件hash，保持plan但改source patient/provenance字段不会因plan seal被识别。主代理随后加入 `manifest_snapshot_sha256`，按实际保存字节计算，N1和N3的restore都先核这一hash；已逐处读源码确认。它与原manifest字节hash分列，避免将重格式化snapshot误认为原文件。此项未另启动CLI，由主代理统一集成验证；没有本批已有科学结果被改动的证据。

## 已核设计/实现边界

- **N1梯度公平：** Poisson/NB/joint的point梯度能够更新interaction场，protected的point梯度被阻断。相同seed产生相同共同参数初始化；NB的每gene dispersion额外参数单独计数。conditional/product-only未训练level，推断不释放这些level。固定人工夹具中protected关系参数与direct conditional逐项相等；joint会不同。这支持路由行为，不证明保护有益。
- **N1容量与预算：** 公共组件、active参数和NB额外参数已分列；不同模式raw loss不可直接当共同科学终点。有限墙时造成不完整fit时显式报告budget_exhausted，不能将不同完成度结果称公平胜出。完整point监督的基线不被错误地套用protected断连点值禁令。
- **N3角色与校准：** mean-fit、geometry-fit、calibration、evaluation患者集合四路分离；API只接收冻结mean预测与feature声明，没有拟合mean。geometry/calibration/evaluation各须一episode/患者；N3数值接口不知道这些预测实际如何产生，仍需来源审计。重复校准/模型或plan修改/换score-family会被拒绝。
- **四路划分成本：** 这些角色消耗来源独立患者，不能用更多切片或episode增加K。alpha=0.10时仅有限q就要求9名独立校准患者，另外还需mean、geometry和evaluation资料；23名患者在数量上存在分配可能，不等于模型可学、交换性成立或统计估计足够精确。HER2ST的8患者不能靠四路划分解决这个不足；未来若用交叉拟合共享资料，必须另行定义完整信息边界和适用理论。
- **空episode：** geometry保留零损失患者，calibration保留其0 score并计入K，evaluation保留0 FDP和0效用；不靠删空患者改变统计单位。大量空episode造成条件于非空报告的表现与患者边际风险不同，当前保证只声明后者。
- **四score比较：** 共享同一mean、geometry、episode和校准患者，分别校准shared_reference、marginal_max、marginal_sum、residual_shared_reference。这是隔离score机制的配平对照，不是各竞品经过各自最优训练后的完整比较。不能观察结果后挑一族仍宣称四族同时覆盖。
- **标签语义：** 文件层在读标签前比对program/episode_rule/contrast_transform hashes与reference atom IDs，随后核NPZ hash及有序atom IDs。数值N3Labels自身只携带对齐后的contrast；上游测量尺度、reference权重/transform真实生成和H&E预测来源仍是已声明、待来源核对的信息，不能称这些hash证明生物真值。
- **文件边界：** archive拒绝越界路径、object/pickle/额外键、ZIP展开超预算和虚假NPY尺寸；推断不resolve/stat/hash labels路径。它读取已制备特征，不完成WSI encoding或原图配准；`real_development`许可/尺度标志检查属于声明门槛。
- **运行记录：** CLI只接受frozen config/manifest，保存新输出目录、config/manifest/source hashes、失败状态，N3先保存预测后开evaluation labels。API本身不是访问沙箱，外部研究者仍可在别处打开标签，运行索引和研究规约不可省略。

## 本轮执行证据与预算

不重复全量测试。定向7项全部通过，unittest耗时3.285秒；含导入进程墙时8.157秒，进程报告CPU0.609秒。覆盖N1同初始化/参数计数、point梯度、protected/direct关系一致；N3空episode与JSON/weights状态回读；FeatureIO推断不访问标签及虚假array header拒绝。详细测试名、当时源码hash与输出在 `work/b07_review/targeted_checks.log`、`targeted_receipt.json`。

首次反例脚本导入正在并行修改的N3测试模块时，因export_pipeline尚未落地而ImportError；随后改为独立构造固定episode，成功复现两项漏洞。该暂态导入失败未解释为科学或数学失败。修复验收仍用同一独立构造脚本。CPU工作远低于本轮40秒限制，没有模型搜索或真实数据fit。

当前可支持的结论是：上述两项接口错误被发现并独立验收修复；已审核心对照/校准行为与规范一致；CLI完整状态接线和snapshot绑定已经源码复核，最后全套与固定文件集成由主代理统一执行。不能据此宣称真实缺陷、性能优势、患者交换性、可复现科学成果或方法原创性已经成立。
