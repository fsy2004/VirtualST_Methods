# B06 计算行为记录

本目录没有真实患者实验。固定人工 Poisson/误差mask仅检查优化、梯度、序列化与精确推断，不支持生物模型、泛化、校准有效性或创新性结论。原始数据、权重不入Git。

运行：`python -m src.run_method_behavior --output work/b06_replay_unique`。输出目录必须不存在；CPU float64，seed=20260919，各分支3次全批更新，共9次optimizer更新，非调参搜索。3个人工训练组、19个人工校准组不是人类患者。源hash随每次输出记录；依赖现有Python3.12.5/NumPy2.4.6/PyTorch2.6.0+cu124。

- `run01_pre_review.json`：首次模型联合调用成功，发生于N1断连读出条件和N3简单基线/ID修复前。保留历史hash及结果；旧未提交中间源码未完整快照，不作为当前源码的可复现实证。
- `run02_post_review.json`：必要修复后的重跑，当前源hash绑定；关系分支在水平更新后逐值不变，double-contrast最大误差约1.25e-16，checkpoint回读逐值相等。人工loss下降只表示本夹具优化可运行。
- `tests.txt`：最终110项全项目行为检查通过（测试体8.545秒）。单元夹具、数值反例和声明校验不能验证来源真实性。新增训练入口另有患者权重/身份绑定测试；`training_regression_red.txt`保留修复前回归失败，`training_review.json`保留独立复核及optimizer溢出失败/修复。

审查前后重要反例/失败均保留在 `literature/b06_independent_review.md`、两机制文档及测试。N1极端log-odds旧直接logZ相减出现负NLL，修为观测表锚定递推；N3字符形式患者列表曾被拆成多个单位且漏拒占位符，修复前6失败子项的原始输出在本任务工具记录，独立复现与修复摘要进入review，并未另存完整owner测试日志。root新增准矩测试首次用不存在的tests包路径调用失败，改用unittest discover后4项通过；此命令错误不算方法失败或有意TDD红灯。

Checkpoint仅在被忽略的work运行目录保留并登记hash；当前不承诺不同PyTorch/硬件的位级一致。SVG架构图为假说/实现信息流，未加入任何人工结果冒充真实图表。
