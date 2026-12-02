# HELIX (B ∘ A) 服务器分阶段验证方案（S0 最小真实验证 → S1 编辑初审标配包）

**核心原则**：先小后大、数据驱动、零盲目烧算力。所有实验均基于 **100% 公开数据 + 冻结公开病理基座（零视觉 ViT 从头训练）**。

---

## 一、推荐服务器硬件配置

因为 `HELIX (B ∘ A)` 可训练参数仅 **0.35M–0.50M**（训练峰值显存 `< 6 GB`），服务器瓶颈主要在**一次性冻结基座特征提取**与 **Visium HD / Xenium 大图内存读取**，完全不需要昂贵的多卡 A100/H100 集群：

| 配置项 | **最低够用（强烈推荐，性价比最高）** | 舒适提速（预算充裕时） | 说明 |
|---|---|---|---|
| **GPU** | **1× RTX 4090 (24 GB)** 或 **1× A100 (40 GB)** | 1× A100 (80 GB) / L40S (48 GB) | `UNI2-h` / `Virchow2` BF16 批量抽特征仅需 10–14 GB 显存；`HELIX` 训练仅需 3–6 GB |
| **系统内存 (RAM)** | **64 GB** | **128 GB** | `Visium HD`（2 µm / 8 µm）与全切片 WSI 解码吃内存，低于 32 GB 容易 OOM |
| **CPU** | **16 核** | 24–32 核 | `openslide` / `tifffile` 多进程切 patch 与 H5 读取 |
| **硬盘 (NVMe SSD)** | **S0: 200 GB / S1: 500 GB** | 1 TB | 原始 WSI 占 ~150–300 GB；在线流式 `1536→64` 正交压缩后特征缓存仅占 `< 10 GB` |
| **网络与权限** | 顺畅访问 HuggingFace 与 10x S3 | 同左 | **租卡前务必先申请好免费学术 Token**：`MahmoodLab/UNI2-h`、`paige-ai/Virchow2`、`MahmoodLab/hest` |
| **预计耗时** | **S0 约 12–24 小时**；**S1 约 2–4 天** | S0 约 6–12 小时；S1 约 1.5–2 天 | 特征只抽一次并持久化，后续迭代模型每轮仅需数十分钟 |

---

## 二、Stage S0：最小决定性验证（先确认创新与 SOTA 真正成立，再决定扩大）

**目标**：用最小算力直接回答上服务器最核心的两个未知数：
1. 换上 2026 主流强病理基座 **`UNI2-h`** 后，我们的 `SO(8)` 正交层束 + 零细标签 $\tau^*$ 标定是否依然显著赢过 `DeepSpot2Cell / iStar / MIST`，而不是被强基座拉平？
2. 在 **真实高分辨率物理金标准（`Visium HD` + 配对 `H&E–Xenium`）** 上，我们的质量守恒亚点场 + $\tau^*$ 标定能否真正恢复细粒度空间表达？

### S0 精选最小数据集（共 3 组公开数据，总下载量 < 60 GB）
1. **10x 官方 `Visium HD`（1–2 张公开切片，如 Human Colorectal Cancer + Human Lung/Breast）**：
   - 天然提供 **16 µm（粗）→ 8 µm（中）→ 2 µm（超细）** 同片多尺度金标准；
   - **验证任务**：仅用 16 µm 粗计数训练 + `16→32 µm` 零细标签自相似标定 $\tau^*$，直接评估 **8 µm 与 2 µm 真实细计数**，对决 **raw 与同等 $\tau^*$ 标定的 `iStar` / `DeepSpot2Cell`**。
2. **10x 官方配对 `H&E–Xenium`（2 张公开切片，如 Human Breast Cancer Rep1/Rep2）**：
   - 将细胞分割多边形与 token 重叠面积直接写入 `capture_W`；
   - **验证任务**：① 粗区域（55 µm 虚拟点聚合）监督 → 真实单细胞表达预测；② 肿瘤-基质真实单细胞边界锐度 `E2` 与 `R=I` 消融。
3. **`HEST-1k` 单器官现代多患者子集（30–40 位严格去重患者，乳腺或结直肠癌 Visium）+ 1 份组织匹配公开 scRNA-seq 先验**：
   - **验证任务**：5 折患者交叉验证，验证 `UNI2-h` 下 `E1 / E2 (含 R=I 消融) / E3 (组织匹配先验零样本未见基因) / E4 (Mantel r)` 对决 `DeepSpot / MIST / TIGEM / CGL`。

### S0 硬核 Go / No-Go 门槛（全过才扩 S1；否则先低成本迭代）
- **Gate S0-1（物理超分真 SOTA）**：在 `Visium HD`（16→8 µm）与配对 `H&E–Xenium` 上，统一 `HELIX (B ∘ A)` 对比同等加 $\tau^*$ 的 `iStar+τ*` 与 `DeepSpot2Cell+τ*`，在 `Within PCC`、`Within RMSE`、`Top-8 PCC` 至少稳赢两项，且 `Within RMSE` 严格优于 `Uniform`。
- **Gate S0-2（强基座不拉平）**：在 `UNI2-h` + `HEST-1k` 现代队列上，`HELIX (B ∘ A)` 在 `E2 边界`（`R=I` 消融显著）和 `E4 共表达 Mantel r` 依然显著领先 `DeepSpot / MIST`，且接上组织匹配 scRNA 后 `E3 零样本未见基因` 拉开明显差距。

---

## 三、Stage S1：过一区编辑初审的最小送审包（S0 绿灯后执行）

严格克制体量，只补齐一区（*Nat. Commun. / Genome Biol. / MedIA / IEEE TMI / BIB*）编辑初审与送外审必需的 **4 块核心证据**：
1. **双基座解耦验证**：增加第 2 个冻结基座 **`Virchow2`**（自动剔除 4 个 register tokens），在 `Visium HD` + 1 个多患者器官上复现增益；
2. **3 器官多中心 `HEST-1k`**：扩至 **乳腺 + 结直肠 + 肺** 共 3 个代表性器官（严格按原始研究与患者去重，总计约 90–120 位患者，含独立外部中心切片）；
3. **官方强竞品齐备**：正式跑通官方 `iStar`、`DeepSpot / DeepSpot2Cell`、`MIST`、`TIGEM`、`CGL`；
4. **1 组高颜值下游生物学验证图（全公开数据）**：在配对 `H&E–Xenium` 上展示 **肿瘤浸润前沿（invasive margin）边界锐度可视化 + 三级淋巴结构（TLS）定位 + 空间配体-受体共定位保真度**（直接视觉兑现 `SO(8)` 层束保边界 + Fission 保共表达 + $\tau^*$ 无幅度过冲）。

### 明确留给返修（Revision）再补、初审暂不做的重活
- 全量 `HEST-1k` 10–18 器官泛癌大盘；
- 第 3、4 个病理基座（`H-optimus-1` / `CONCH` / `Prov-GigaPath`）；
- 万例 `TCGA` 泛癌生存与免疫响应下游分析；
- `SRast` / `SpotZoomer` / `GHIST` 等非纯 H&E 或额外扩展对照。

---

## 四、上机前本地准备与一键运行命令（代码包已完成并通过 10/10 单元测试）
1. 申请并测试通过 HuggingFace 学术权限：`MahmoodLab/UNI2-h`、`paige-ai/Virchow2`、`MahmoodLab/hest`；
2. 本地已实现并通过单元测试的 **Stage S0 服务器代码包**：
   - `src/virtualst/server/encoders.py`（`UNI2-h` / `Virchow2` / `Kaiko` 冻结特征提取 + 自动剔除 8/4 个 register tokens + 在线流式 `D→64` 正交压缩 + 原子断点缓存）；
   - `src/virtualst/server/datasets.py`（10x `Visium HD` 16/8/2 µm、`H&E–Xenium` 细胞多边形 `capture_W`、`HEST-1k` 严格 `(study_id, patient_id)` 去重与 5 折划分、组织匹配 scRNA-seq 先验构造）；
   - `src/virtualst/server/models.py`（多基座兼容 `ServerHELIX_A` / `ServerHELIX_BA_Field` + O(N log N) `cKDTree` 空间图 + 变子数精确 FP64 守恒校准 + Go/No-Go 门控评估）；
   - `scripts/17_server_s0_preflight.py`（上机硬件/依赖/HF Token 权限一键体检）；
   - `scripts/17_server_s0_lockin.py` + `scripts/s0_config.example.json` + `requirements_server.txt`（支持 `--resume` 断点续跑与 `--dry-run-synthetic` 本地仿真）。
3. **租到服务器后直接运行的 3 条命令**：
```bash
# 1) 安装依赖并体检 GPU / RAM / 硬盘 / HuggingFace Gated Token 权限
pip install -r requirements_server.txt
export HF_TOKEN=hf_你的学术Token
python scripts/17_server_s0_preflight.py --cache-dir /data/helix_s0

# 2) 复制配置模板并填入下载好的 Visium HD / Xenium / HEST-1k 路径
cp scripts/s0_config.example.json s0_config.json

# 3) 一键跑通 S0（支持断线后 --resume 续跑，自动输出 Go/No-Go 报告）
python scripts/17_server_s0_lockin.py --config s0_config.json --encoder uni2-h --cache-dir /data/helix_s0 --resume
```
