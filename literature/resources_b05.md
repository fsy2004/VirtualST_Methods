# B05：服务N1/N3的资源与可行性审计

日期：2026-09-19；D018。只读元数据与固定源码，不进行科学拟合、原始数据/权重下载、安装或条款接受。完整清单、文件字节、固定版本和来源hash见 manifests/resources_b05.json；实际网络日志见 search_b05_resources.jsonl。

主代理后续增量另见search_b05_root.jsonl（1查询/3读取）。[Phikon v1固定revision](https://huggingface.co/owkin/phikon/tree/057cc0295895c2df3dd7681a89680da6015cbefe) API显示public、gated=false，一份model.safetensors为345,579,424 bytes，LFS SHA256见manifest；pytorch_model.bin是另一格式，无需两份都取。模型卡称40M TCGA tiles；预训练坐标归档另134,874,238 bytes，未取得，不宣称与候选患者无重叠。[模型卡所链接的许可](https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt)对非营利实体、非商业使用以及衍生结果有要求，不是Apache 2.0；链接main的许可本轮以本地字节hash固定、未核commit。需机构/用途及条款授权核对，未下载、使用模型或接受条款。已核标准缓存没有此模型不等于全盘不存在。原下文Phikon仅候选的记录是此次跟进前状态。

**建议下一步优先闭合ST-Net原始文件清单，同时核一个可直接取得的基础病理编码器。** ST-Net的多患者、多切片结构更贴近N1的固定测试片配对诊断。HER2ST是已有成本清楚的较小备选；SEAL是需单列访问与预训练预算的强对照。不能因为SEAL受限、完整HEST很大，就判定真实实验不可开展。

## 多患者多片：新增了什么可执行依据

[ST-Net对应Mendeley v5原站](https://data.mendeley.com/datasets/29ntw7sh4r/5)实际可读，DOI为10.17632/29ntw7sh4r.5，2021-11-30；页面明确23位患者的三重复、metadata.csv记录患者/重复/分型，许可CC BY 4.0。其v2已经删除坏spot资料23901_C1；这是原始版本历史，不能当本项目新排除或悄悄恢复。

复用已固定的HEST_v1_1_0.csv（Git blob c4348a7787c030e403bebd73639892305b61970d），按完整来源标题筛得68片、23个患者标签：22人各3片，BC23901有2片，与原站历史一致。**这还不是原始metadata.csv逐项回核，也未证明与其他来源患者完全独立。** HEST的study_link指向来源测量协议论文，不应误当He等预测论文的DOI。此次没有读取标签性能、按表现选患者。

接收的Mendeley HTML只有Files容器，没有文件大小与可下载文件列表；所以总量、具体两个切片/患者的大小均保持unknown。后续应先取原站文件metadata，再选定版本/映射和预算，不能先启动Download All。

|资源|患者/切片及用途|已核大小|当前限制|
|---|---|---:|---|
|ST-Net Mendeley v5|原站23患者；HEST68片；适合审计多片患者留出诊断|unknown；未取得文件列表|原始metadata.csv、大小/hash、图像标尺和可用强表示待核|
|HER2ST每人前两片成本场景|A1/A2…H1/H2，8患者16片；仅用于估算多片诊断资源|48组件167,986,171 bytes；扣已有B1后162,467,399 bytes|这是成本示例，不是选定实验切片；需要大资源授权核对，GitHub各文件再分发许可未知|
|完整HEST-bench固定列表|296个文件；应按来源和器官子集考虑|42,245,069,877 bytes|不建议全量；大部分是图像patch和adata，不能把sample数当患者数|

HER2ST与HEST的SPA119–SPA154仍是同源8患者。已有B1仅5,518,772 bytes，三个文件保持原位。没有新增原始输入。

## 比例尺和坐标不能省略

ST-Net的HEST metadata为Spatial Transcriptomics，spot直径100 μm、中心间距200 μm；estimated pixel size范围0.6711664349890365–0.7033720742830405 μm/px。这里的“estimated”必须保留：不能当作本项目已核的原扫描标尺。各片参数不同，不能用固定224像素便称同物理支持域。

后续具体检查必须覆盖：

- 原图、重加工图、spot坐标是否属于同一图像版本；不能混用原坐标和HEST变换后的图像。
- 原始浮点pixel_x/pixel_y、array x/y与由舍入生成的spot ID分开，检查行列/xy顺序、缩放、旋转及图内范围；图内范围通过仍需组织位置视觉核对。
- 阵列中心间距与估计MPP可以作一致性线索，但不能拿该估计反过来“独立证实”自身。
- N1的图像上下文范围和N3区域合并尺度在μm下定义；粗区域正确不能扩散为内部细区域正确。

## 强表示：SEAL取得具体版本，但不是唯一选择

SEAL的官方[固定commit](https://github.com/mahmoodlab/SEAL/tree/2137d8d892a9aa889c200b7794ce0c9b7afadf7e)为2137d8d892a9aa889c200b7794ce0c9b7afadf7e，tree为cfc01e9be10df7732bc4db338bfe4356280249fe。完整树未发现LICENSE或预计算embedding文件；cache/organ_ids.json是元数据，不是表达特征。README定位为inference code，不能据此宣布完整训练复现资源已发布。

[HF模型metadata](https://huggingface.co/api/models/MahmoodLab/SEAL?blobs=true)读取成功，revision c20762e7a04551e21e62c083a9c443bdbc48cb89、private=false、gated=auto、模型卡license为cc-by-nc-nd-4.0。只查询了公开metadata，没有登录、接受条款或下载文件。

|HF文件|声明bytes|
|---|---:|
|seal_conch_vision.pth|10,708,654|
|seal_conch_omics.pth|23,797,029|
|seal_univ2_vision.pth|19,065,552|
|seal_univ2_omics.pth|39,565,235|

这些不是完整运行成本。固定load_model.py第139–187行经encoder_factory初始化预训练基础模型，完整基础权重、额外依赖、许可证与计算成本仍待逐项核定。不得以“vision文件只有10.7 MB”暗示编码器全部可立即使用。模型卡与代码/基础模型许可也不能互相替代。

可行替代应独立核查[Phikon](https://huggingface.co/owkin/phikon)、[Phikon-v2](https://huggingface.co/owkin/phikon-v2)等。它们由实际读取的HEST官方README提供链接，本资源分支未再调用各自API，具体大小、许可和访问条件保持unknown；不把未知写成受限。SEAL的训练患者/源样本及基础编码器污染仍未知，若取得其特征也须单列分子监督与预训练信息预算。

本项目data目录只有B1；本分支检查标准HF缓存下已知病理模型名称，未找到对应仓库目录。主代理还核了标准torch缓存与运行时；此处不声称全磁盘没有重命名权重/特征，也未读凭据。

## HEST-bench：有可选子集，尚未找到已核的小embedding包

[HF数据metadata](https://huggingface.co/api/datasets/MahmoodLab/hest-bench?blobs=true)固定revision b039b5965ed7092f280d4f336da7972ef9a10e1a，public且gated=false；296文件总量42,245,069,877 bytes。[固定HEST README blob](https://api.github.com/repos/mahmoodlab/HEST/git/blobs/fd1dab1e1d652296986e879c7dfd0aa7bc42250e)声明HEST/benchmark为CC BY-NC-SA 4.0，不能据本次无gate省去来源许可核查。

列表包含adata、patches、切分/基因JSON以及两份111,292,151-byte CTransPath权重，没有独立feature/embed命名文件；**H5内部未读，因此只说没有查到单独的预计算embedding发布包，不能断言所有H5都不含特征。** 也未穷尽其他发布渠道。

将文件ID与已有固定metadata关联后：

- PRAD有23片但只有2个患者标签，不能变成N3的23位校准患者；adata约1.18 GB、patches约9.79 GB。
- CCRCC有24片及24个患者标签；adata约2.37 GB、patches约11.60 GB。这些是metadata标签，源患者和预训练独立性仍须审核；单片/患者也不能独自做N1同患者其他片可见的对照。
- IDC4片对应4标签，LYMPH_IDC4片对应另4标签；来源/关系核对后再定是否合并，不能以器官目录当独立机构。
- COAD存在空patient字段。unknown不得用sample ID补齐。

因此资源选择要服务问题：N1优先多片患者来源，N3优先真正独立的校准患者与预定义报告单位；同一个便利benchmark未必同时满足。

## 最小否证、认证边界和下一实际动作

1. **N1开发诊断**：原始ST-Net身份/文件/标尺核齐后，固定测试切片，在训练含同患者其他片与完全排除患者两条件下比较，配平表示、训练量、面板与调参机会；差异/排序、水平和预定义区域效用分别报告。若强表示简单基线已足够，则停止新增条件关系机制。仅出现部署差距不证明背景因果。
2. **N3先算可认证性**：23总患者还需分给训练、策略开发、校准和测试，不等于23校准患者。8位HER2患者尤其适合开发诊断，不应承诺95%非平凡覆盖或低错误报告认证。用更大spot数、重复切片或种子不能补足患者数。
3. **当前真实阻塞具体为**：ST-Net文件metadata/bytes和原始患者crosswalk；基础病理编码器实际许可/大小；原图标尺与对齐；预注册的患者角色、报告单位与拟合/时间预算。普通本地规范与行为验证可继续，资料未齐时不以弱图像描述符运行后宣称N1已失败。
4. 没有锁定最终确认数据；后续读取用于挑选机制/端点的数据必须标开发。大下载、模型条款与安装需在具体清单齐备后核授权，本批没有发起。

本分支实际2关键词＋8直接原站/API/源码读取，全部传输成功；Mendeley HTML不是JSON，helper的返回预览标为error仅指JSON解析不适用，不是网络失败。日志逐项保留URL/status/cachehash，达到额度即停止。没有科学结果、新数据或权重。
