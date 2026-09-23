# B10本机资源与服务器门槛

依据 AGENTS、PLAN v1.8、STATE、D032 和原始研究要求。B10仅检验N3共同错误成本前沿的标量机制；N3主线与真实证据目标不变，N1备用、A1–A3冻结。窗口为2026-09-23 13:41:55–14:21:55Z，人工CPU≤120秒。

本机数据：data目录当前只见HER2ST固定commit下B1一片，counts 657,516、H&E 4,850,462、positions 10,794 bytes，共5,518,772 bytes；与manifests/resources_b07.json的本地SHA256记录一致。只支持单患者B的开发管线检查，不是独立患者队列。登记的ST-Net全队列原文件和Phikon目标目录当前均不存在；没有项目内已登记预计算特征或权重。ST-Net清单是68片/23患者的来源标签及大小，不是已取得数据。Phikon权重345,579,424 bytes未下载。最近设备快照（9月18日）记录i9-13900HX、约16.9GB RAM、RTX 4060 Laptop 8,188MiB；日期较旧。已读src/server_preflight.py，未运行。

开机不能补齐许可与身份：Phikon非营利实体/授权签字人、赞助与衍生物条款及预训练重叠未核；HER2ST扩展下载再分发许可未知；ST-Net原图、counts和坐标未取得。患者/组织块独立性、校准/评价角色、ST噪声、配准和原图物理尺度仍未闭合。HER2ST全队列仅8患者；有限q至少需9名独立校准患者（90%）或19名（95%）。硬件不能创造授权、独立患者或可靠测量。

B10可在本机用少数有理数/小矩阵核对分解等价性、符号冲突及T/J界，直接与精确oracle比较；不需RNA、WSI、encoder、训练或GPU，适配120秒人工CPU上限。结果只支持算术/机制否证，不支持患者效果或方法有效性。

只有R0/R1需冻结模型在获授权的多患者WSI上提特征/拟合时才请求开机。请求前冻结：逐文件来源/版本/hash/许可，患者与切片角色，encoder及预处理，强predictor、L/F/query、风险与测量预算、主终点/基线、一次任务、输出和停止条件。具体工作可为同一冻结特征上的患者分组N3风险/收益比较。GPU型号与显存、RAM、临时及embedding磁盘、I/O和用时目前均未知；不从文件大小推算，待输入清单和小批预检后填。依据：outputs/B07_RESOURCES.md、manifests/resources_b07.json、manifests/her2st_b1_acquisition.json、manifests/environment_20260918.json。