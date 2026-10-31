# D407：先做最小本地真实增量

原始目标保持不变：形成实质有用的H/tissue/molecular/native H-only方法，并以真实患者分组原始计数MSE对强同信息参考取得>=20%增益；独立确认、论文和复现仍未完成。

原话已完整写入DECISIONS D407、PLAN21.16和同一scientific_loop。当前graph epoch3/revision146。服务器扩展需要实际方法优势；服务器兜底需要这个最小任务自身的实际资源失败。旧全F3失败、工程测试和拟合资格不能放行。

已实际尝试的小验证：B1/D1训练、A1查询；每位患者一个仅按H网格几何选定的完整6x6窗口，各36个H；固定hash256基因；既有冻结768维图像特征加几何；训练患者内重新归一化。输入约0.87MB，无新编码器或大Hprepare，保留原生计数/缺失/真零。五项比较C/C0/GU/G0/ridge，采用强参考包络和机制移除。它只是缩小输入的开发版本，不代表全输入或独立确认。

本地运行真实结束：ridge返回；teacher在180秒阶段预算内未达充分性，总187.907秒。最后接受状态为10轮GEM、661次H梯度，H gap27.958、emission relative gain0.00287；阈值仍为1e-3/1e-4。进程private peak约1.54GB，没有资源保护停止。其他四个学习器未启动，A1计数与评分未打开。

因此：目前仍没有可报告的方法增益；这是优化不充分，不能判方法无效，也不能用作上服务器理由。graph已转向有限学习机制重构/修复，两个服务器分支继续阻塞。旧任务不重启，不通过换种子/患者/基因或只加预算寻找胜出。

关键事件：D407.requirement.recorded；D407.small_input.actual_closed；D407.minimum_runtime.pass；D407.local_minimum.actual_begin；D407.local_minimum.OPTIMIZATION_INCOMPLETE；D407.finite_learning_reconstruction.OPEN；D407.optimization_failure.route。

科学前沿仍为OPEN的D407_LOCAL_MINIMUM_AFTER_SUBSTANTIVE_REPAIR，依赖实际有限学习修复；这次失败的卡保持已消耗，不重启。
