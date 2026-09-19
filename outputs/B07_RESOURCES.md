# B07：最小实施资源与仍需闭合的条件

2026-09-19；D022。本轮仅读取官方 metadata/许可，未取得表达矩阵、组织图像或权重，未接受条款、安装或启动服务器。完整文件名、bytes、源声明 SHA256、患者—切片—组件映射见 `manifests/resources_b07.json`；逐请求记录见 `literature/search_b07_resources.jsonl`。

## 已闭合的具体缺口

[ST-Net 对应 Mendeley v5 原站](https://data.mendeley.com/datasets/29ntw7sh4r/5)的 [官方 file-list API](https://data.mendeley.com/public-api/datasets/29ntw7sh4r/files?folder_id=root&version=5)返回 **273 个文件、758,214,615 bytes**。其中包含68切片各4组件与一份 metadata.csv。API为所有文件给出大小、内容 SHA256、文件/内容 ID；原始文件未取得，这些 hash 仍是源声明。

本轮读取 metadata.csv **7,857 bytes**，本地 SHA256 `997ba1b948fdff8529442a0c28f1f0a02cdb74c92b5bb3d21c4910244bb63e56` 与 API 一致。原表为 **68切片/23患者**；22患者3片，BC23901为2片，与原站早期移除坏数据23901_C1的历史一致。每行4个文件引用全部在源清单内。HEST同源68条的 patient/subseries 可逐项对应，不能再算另一套独立数据。

**接口关键纠错：源表 `spot_coordinates` 指向 `spots_BT*.csv.gz`，而 `*_Coords.tsv.gz` 是 `tumor_annotation`。** 不能根据“Coords”文件名将肿瘤标注当成 spot 坐标，也不能让这些标注悄悄进入 H&E-only 部署特征。

## 可审查成本场景

|材料|范围与确切传输量|服务的实验|当前状态与位置|
|---|---|---|---|
|ST-Net v5 全部核心输入|68片/23患者，counts+H&E+spot coordinates **757,994,033 bytes**；另 metadata 7,857 bytes|完整多片开发资料；患者切分后N1关系比较和N3患者episode构建|原文件未取得；拟 `data/STNet/mendeley_v5/`|
|ST-Net 每患者两片成本场景|按replicate字母序前两片，46片/23患者，3组件 **510,197,714 bytes**；含metadata **510,205,571 bytes**|多患者多片较小起步，保留同患者其他片诊断所需结构|只是metadata成本场景，不是科学纳排或最终split；选片仍须按用途冻结|
|HER2ST 既有较小替代|A1/A2至H1/H2，16片/8患者，48组件 **167,986,171 bytes**；已有B1三组件 **5,518,772 bytes**，需新增 **162,467,399 bytes**|较低成本N1多片开发与管线可行性|来源commit `85df7411b987a7dec3feff9718b869a7a82091ec`；拟继续其已登记目录；较大获取未授权，GitHub组件再分发许可未知|
|Phikon v1 一份权重|固定revision `057cc0295895c2df3dd7681a89680da6015cbefe`，model.safetensors **345,579,424 bytes**|两机制配平的候选强病理表示|已登记目标目录不存在，未下载；另一个bin格式不必重复取。大小来自本日B05官方API快照|
|Phikon预训练坐标归档|**134,874,238 bytes**，独立于权重|预训练患者/切片重叠审计的候选材料|未取得；不能因同为乳腺或不同数据集名就宣称无污染|

ST-Net原站已读许可为CC BY 4.0；保留归属及版本。HER2ST同8患者的HEST再发布不能补独立样本。以上数字是下载文件量，不是解压后存储、embedding大小、RAM或服务器运行费；后者尚无真实文件/运行，不编数字。没有确认到可直接取得、带患者与预训练来源证明的小型官方预计算 embedding。

## 物理支持与测量边界

ST-Net原metadata只有类型、患者、replicate和4组件名，没有扫描尺度字段。既有HEST记录为spot直径100 μm、中心间距200 μm，estimated mpp范围 **0.6711664349890365–0.7033720742830405 μm/px**，68条均无embedded mpp。这些参数属于衍生图像记录，尚未证明与待取得原JPEG的尺寸、方向、裁切和坐标变换相同。

可执行的闭合路径是核原图尺寸/方向与 spot linkage，取得原标尺，或在来源支持200 μm格距时用坐标格点拟合像素尺度并报告残差、估计状态及尺度敏感性。不能把224像素固定patch直接解释为同一个物理范围，也不应把暂缺扫描器元数据误写成永远无法估尺度。HER2ST的物理支持与配准仍需同样审计。ST实测count是匹配支持的含噪参照，不是均值double-log contrast的无误差真值。

## Phikon尚缺的授权信息

本轮将模型卡链接的许可固定到 [LICENSE.txt commit 371d1dc](https://raw.githubusercontent.com/owkin/HistoSSLscaling/371d1dc40fe8016be2d2dce81d1aba2da72298cd/LICENSE.txt)，bytes/hash与B05缓存完全一致。其开头及Section 1/2/3把非营利实体、非商业研究、接受条款的代表权限以及衍生物/结果下游用途列入条件；公开、ungated或“科研目的”本身不能证明资格。

真正需要核对的是：使用主体的法律实体及营利属性；谁可代表该实体接受条款；是否含委托研究、商业资助/向营利实体转移结果的安排；embeddings、训练衍生物和结果计划怎样分享及其下游条件，若有专利/商业计划也需相应核对。当前没有这些事实，故保持授权未知，不代接受条款。本轮没有要求用户逐项回应，先给出这一集中清单。

如果已有合法取得且来源清楚的强病理表示，可作为替代再核来源/输入规范；否则另审适合的明确许可编码器。手工图像描述符可验证adapter行为，但不能替代强表示后宣称N1缺陷成立或不存在。

## 对N1/N3能支持什么

- N1：ST-Net来源表已具备多患者多片映射及逐文件成本，足以准备真实适配和患者分组计划。尚不证明组织块独立、预训练不重叠、计数模型正确或关系缺陷存在。须按R0用途先选条件分布/均值关系对象，不能依赖有利指标临时选择。
- N3：有限 corrected split-conformal q 的必要条件为 `ceil((K+1)(1-alpha))<=K`；alpha=0.10需K≥9，alpha=0.05需K≥19。这只避免必然q=∞，不保证非空或有用报告。HER2ST全部只有8患者，即使全给calibration也不满足前者，真实训练/校准分开后更少。ST-Net的23个source patient标签在数量上可分出9名校准及训练/评价患者，实际角色、交换性和效用仍须冻结/核查，23不能直接写成23名校准患者。
- 本轮没有跨库独立性认证，不能未经来源核查把HER2ST与ST-Net直接相加为新独立队列，也没有选择最终确认资料。源metadata和文件清单不是科学结果。

本轮只复查已登记的项目data/encoder目录：ST-Net和Phikon目标不存在；B1三文件在原位，大小与重新计算SHA256保留manifest。没有全盘或隐私目录扫描。

## 实际预算及下一依赖

0关键词查询、8次直接读取；6次内容成功，1次HTTP404、1次HTTP200内应用400均保留。成功内容缓存 **887,040 bytes**；静态官方UI bundle仅用于查明公开API路径，未执行。metadata.csv属于样本来源信息读取，不是RNA/图像下载。未使用剩余关键词额度补无关材料。

资源阶段已收束：文件清单与Phikon固定许可缺口已具体化。下一实际依赖是原文件/强表示获取授权、真实物理支持与身份审计、测量对象和患者角色/有限运行预算冻结；方法接口实现与人工行为检查可并行继续。
