# 当前状态

更新时间：2026-09-19。用户D016已选N1/N3，D020将当前重心设为创新范式、计算机迁移、模型代码、理论与实施准备；后续拟租H800/RTX PRO 6000做证据链。B06_METHOD完成方法候选与实现准备，110项行为测试通过。**没有真实模型训练、有效性、新颖性或期刊达标结论。** 不重复要求选方向，不继续旧A1–A3。

恢复：AGENTS → 完整USER_RESEARCH_PROMPT.md → PLAN v1.2/本文件 → D016/D020/D021 → protocols/method_spec_v0.2.md及outputs/B06_METHOD_BLUEPRINT.md，再查当前证据/Git。原prompt哈希未变，不能用摘要取代。B05直接基线和旧pilot是历史/对照，不是当前默认执行队列。

## 已完成与证据

- N1：可微精确四格条件目标、相容交互场、Cartesian关系图、保护关系的水平恢复；加入简单cross-product准矩以挑战Poisson依赖。B05固定矩罚项仍仅二次基线，不复活旧创新主张。NB反例、零信息、断连gauge和不可见水平限制明确。
- N3：共享参照错误集合score、可训练probit几何、患者split-conformal预算、精确有理oracle和同语义报告；max/sum及full-residual强直接对照。仅一个固定程序/参照、一个预定≤24等面积原子episode，未实现全片规模。保证是特定交换条件下的边际tail FDP，不是每患者或任意shift保证。
- 实施：src/method_training.py绑定训练角色、来源患者、完整支持与gene/spot顺序，患者等权，step/墙时上限，断连只发关系；CPU已测、CUDA未测。原WSI读取/图像编码/真实特征文件适配及训练恢复尚未完整验证。server_preflight仅只读能力。
- 110项行为测试通过（67既有+43新增）；独立复核发现并修复N3患者字符串/占位ID、训练包导入/非法count容器和optimizer后非有限参数。N1数值递推修复负NLL；推导审查纠正断连自由度及NB下条件NLL与均值目标错位。独立审查不是科学验证。
- experiments/B06_behavior保存人工9步优化run01和必要修订后的run02、源hash、测试日志、修复前失败和独立训练审查。关系分支保护、double-contrast数值恒等与checkpoint回读通过；人工loss下降不是患者效应。架构SVG及生成器已渲染目检。
- 本批24查询+52直接读取=76操作，累计121关键词/439操作；89来源族/93抽取观察，净增11论文族及1技术vignette，STFlow同族升级。50条year=2026不等于首次公开数。检索未饱和，正式版本/gnm/Morpho-FM等缺漏保留。Nature Content Types/Reporting standards重读成功，aims/submission部分失败留日志。
- 原prompt、旧28文件及3核心产物hash、G0输入核验保持。B03 B1仍只有单片结构审计，HER2ST–HEST同8患者不能当独立队列。所有原数据/权重/论文缓存留原位并不入Git。

## 未通过或未知

真实患者上强简单模型仍有何缺陷；N1相对条件模型/准矩的增益与非Poisson适用性；N3相对max/sum的额外效用与足够独立校准K；真实身份/物理支持/配准、编码器许可及预训练重叠。真实基因/程序/参考/τ、主终点与总fit预算未冻结；没有最终确认队列。确认/期刊结论不能靠本版代码补齐。

N1目标必须在R0根据用途和可得测量明确：条件分布NLL不独自判定NB均值关系正确性。N3 episode/score/模型须先固定再开calibration；多个切片/episode不能增加患者K。特征和身份声明通过不证明其内容来源真实。

## 下一步与授权

PLAN的B07_METHOD尚未启动：最多60分钟，完成同网络/同对象的强直接对照及真实feature/role连接；科学R0/R1前闭合测量/资源/冻结字段和实际运行清单。普通实现继续，不以租卡等待或通用搜集替代机制工作。真实资源需求一次列清版本/字节/许可/用途/替代；未获租赁、安装、大下载、条款或服务器启动授权。重大主线改变交用户决定，N1/N3深入已有授权。

私有Git目标fsy2004/VirtualST_Methods、main；实际提交与远程核验以work/git_sync_receipt.json为准。方法规范、配置、文献元数据、小型人工结果可常规同步；不公开发布/投稿/联系/后台监测。关键验收在manifests/b06_audit.json和outputs/verification.json；本项目科学结论仍待真实证据。
