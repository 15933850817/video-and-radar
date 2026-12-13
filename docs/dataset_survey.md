# 面向实体行走机器人的 4D 毫米波雷达-视觉融合与语言导航——全维度数据集深度调研报告

> **调研范围**：涵盖 4 大类共 **18 个**经过核验的公开数据集（主融合 4D 雷达+视觉集、机器人/手持短距 4D 雷达+IMU 集、恶劣天气与非结构化路面纯视觉集、自然语言导航与指令接地集），重点核查了**真实下载门槛、隐私/政策限制坑点、传感器型号、标注格式、磁盘占用**及在论文中的精确分工。  
> **配套预研报告**：[detailed_pre_research_report.md](./detailed_pre_research_report.md)

---

## 目录
1. [核心调研结论与三大“避坑预警”](#1-核心调研结论与三大避坑预警)
2. [第一类：4D 毫米波雷达 + 视觉主融合公开数据集（核心主实验）](#2-第一类4d-毫米波雷达--视觉主融合公开数据集)
3. [第二类：机器人/手持/ROS 4D 雷达 + IMU 数据集（贴合行走机器人视角）](#3-第二类机器人手持ros-4d-雷达--imu-数据集)
4. [第三类：恶劣天气与路面通行性纯视觉数据集（伪标签与质量分支验证）](#4-第三类恶劣天气与路面通行性纯视觉数据集)
5. [第四类：自然语言指令与具身导航数据集（语言解析与接地评测）](#5-第四类自然语言指令与具身导航数据集)
6. [推荐的“最小成本最高产出”论文数据集组合方案](#6-推荐的最小成本最高产出论文数据集组合方案)
7. [下载申请实操顺序清单（第 1 周立即可办）](#7-下载申请实操顺序清单)

---

## 1. 核心调研结论与三大“避坑预警”

经过对官方 GitHub 仓库与最新论文（截至 2026 年）逐一核验，发现 **3 个极易踩坑、必须提前规避的真实情况**：

> **避坑预警 1：TJ4DRadSet 当前官方仓库受政策限制仅公开发布 4D 雷达点云！**  
> 同济大学 [TJ4DRadSet](https://github.com/TJRadarLab/TJ4DRadSet) 官方 README 明确注明：*“Due to policy restrictions, we are currently releasing only the complete 4D radar data”*，且下载申请必须由**导师高校邮箱**发送中文保密协议（每周一统一处理）。这意味着如果你拿不到其 RGB 图像授权，就无法用它做视觉+雷达融合主实验，必须将 **View-of-Delft (VoD)** 设为第一主基准，并同步备选 **S2R-Bench / Dual-Radar / K-Radar / MSC-RAD4R**。

> **避坑预警 2：K-Radar 原始 4D 张量高达 ~16 TB，切勿整包下载！**  
> KAIST [K-Radar](https://github.com/kaist-avelab/K-Radar) 虽然恶劣天气（浓雾/雨/雨夹雪/大雪/夜间）最全，但完整 4DRT 张量每帧约 300 MB、总计约 **16 TB**（官方甚至通过邮寄 16TB 硬盘分发），且原生不含独立雷达点云文件（需从张量稀疏提取）。中小算力团队建议仅下载官方提供的**样例序列（Seq 1 晴天 / Seq 58 大雪）**或已提取的稀疏点云子集做跨天气验证。

> **避坑预警 3：特征级融合训练绝不能拿独立视觉集去硬拼 4D 雷达集！**  
> 融合主干训练必须使用**同一硬件平台时间同步且外参标定好的多模态数据集**；独立纯视觉数据集（ACDC / RSCD / ORFD / ExDark）的正确学术用法是：**（1）训练路面状况教师模型给主数据集自动生成路面伪标签**；**（2）验证自监督视觉质量分支 $\hat{q}_{\text{vis}}$ 在真实雾/夜图像上的可靠性**。

---

## 2. 第一类：4D 毫米波雷达 + 视觉主融合公开数据集

此类数据集提供同步标定的 4D 毫米波雷达 + RGB 相机（部分含 LiDAR 与 IMU），用于论文 **Table I（主榜单 SOTA 对比）** 与 **Table II（退化鲁棒性）**。

| 数据集 | 机构 / 发表 | 4D 雷达型号 | 同步传感器 | 规模与标注 | 环境/天气覆盖 | 磁盘体量 | 获取门槛与官方链接 | 推荐度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **View-of-Delft (VoD)** | TU Delft (RA-L'22) | **ZF FRGen21**（短距 3+1D 雷达） | 4D 雷达 + 双目 RGB + 64 线 LiDAR + IMU + 语义地图 | **8,600+ 帧**，**123,100+ 3D 框**（行人 2.65万/骑行者 1.08万/车 2.69万）+ 追踪 ID | 复杂城市道路（弱势交通参与者极多，**短距尺度最贴近机器人**） | **~15–25 GB** | 高校邮箱注册下载；[官网](https://intelligent-vehicles.org/datasets/view-of-delft/) / [GitHub](https://github.com/tudelft-iv/view-of-delft-dataset) | **★★★★★ 必选主基准** |
| **S2R-Bench** | 北京采集 (Scientific Data / PMC'25-26) | **Oculii Eagle + Arbe Phoenix** 双 4D 雷达 | 2×4D 雷达 + Basler RGB + 80 线 LiDAR + RTK | 含 **S2R-C（晴天）+ S2R-R（真实恶劣异常）+ S2R-S（4 类合成腐败）** | **专门面向 Sim-to-Real 恶劣天气与传感器退化评测！** | **~78 GB**（Figshare 分包） | 公开 Figshare 直接下载，无需漫长审批；[论文/链接](https://pmc.ncbi.nlm.nih.gov/articles/PMC12738582/) | **★★★★★ 强烈推荐（新且无审批门槛）** |
| **K-Radar** | KAIST (NeurIPS'22) | **Macnica RETINA**（完整 RAED 4D 张量） | 4DRT + 环视双目 RGB + 64/128 线 LiDAR + RTK | **35,000 标注帧**，3D 检测框 + 追踪 + v2.0 可见度标签 | **最全真实恶劣天气**：正常/阴天/浓雾/雨/雨夹雪/大雪/夜间 | 全量 **~16 TB**；样例/稀疏子集可控 | 开放服务器账密下载（速度受限）或寄硬盘；[GitHub](https://github.com/kaist-avelab/K-Radar) | **★★★★☆ 选下小样本/稀疏子集** |
| **TJ4DRadSet** | 同济大学 (ITSC'22) | **Oculii Eagle**（长距 4D 雷达） | 原采集含 4D 雷达+RGB+LiDAR，**公开版受政策限制目前仅放 4D 雷达点云** | **7,757 帧**（44 序列），5 类 3D 框（KITTI 格式 Nx8 `.bin`） | 正常光、**强光/眩光、夜间暗光** | 雷达版极小（几 GB） | 需**导师高校邮箱**发中文 NDA（每周一审批）；[GitHub](https://github.com/TJRadarLab/TJ4DRadSet) | **★★★☆☆ 仅雷达有效；需确认能否获图像** |
| **Dual-Radar** | 清华大学 (Scientific Data'25) | **Arbe Phoenix + ARS548** 双 4D 雷达 | 双 4D 雷达 + RGB + LiDAR | 同步多模态 3D 目标检测（含雨夜实拍） | 晴天、阴天、**雨夜** | 中等 | 学术公开维护中；[GitHub](https://github.com/adept-thu/dual-radar) | **★★★☆☆ 备选/Related Work** |
| **OmniHD-Scenes** | 同济大学 (2024–2025) | **6× 4D 成像雷达** | 6 路 4D 雷达 + 6 路相机 + 128 线 LiDAR | **450K+ 帧**，支持 3D 检测、追踪与 **3D 语义占用（Occupancy）** | 晴/阴/雨 × 白天/夜间 | 较大 | [GitHub](https://github.com/TJRadarLab/OmniHD-Scenes) | **★★★☆☆ 适合扩展 3D 占用预测** |
| **WaterScenes** | 西交利物浦等 (T-ITS/arXiv'24) | 4D 毫米波雷达 | 4D 雷达 + 单目 RGB + GPS + **IMU** | 2D 框 + **像素级语义/可通行区域分割** + 3D 雷达点级标签 | 白天/黄昏/**夜间** × 正常/暗光/**强光眩光** × 晴/阴/雨/雪 | 中小 | **完全公开免费下载**，配套完整工具链；[官网](https://waterscenes.github.io/) / [GitHub](https://github.com/WaterScenes/WaterScenes) | **★★★★☆ 极佳跨域恶劣光照验证集** |

> **关键发现**：**VoD（标准短距城市榜单）+ 自建 VoD-C（参照 RoboBEV / L4DR 的 VOD-Fog 协议）+ S2R-Bench（公开 Figshare、自带真实恶劣天气 S2R-R 与合成退化 S2R-S）**，能彻底绕开 TJ4DRadSet 缺图像的政策卡点与 K-Radar 16TB 存储瓶颈！

---

## 3. 第二类：机器人 / 手持 / ROS 4D 雷达 + IMU 数据集

因为你要做**实体行走机器人**，下面 3 个面向机器人/ROS/SLAM 采集的 4D 雷达数据集在**传感器视角、短距范围（12–15 m）、高频 IMU 姿态抖动与人工烟雾场景**上与你高度契合：

| 数据集 | 采集平台与场景 | 核心传感器 | 规模与特点 | 对你课题的独特价值 | 官方链接 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MSC-RAD4R** *(RA-L'23)* | ROS 平台；城市、乡村小巷、**校园人工烟雾（Artificial Smoke）**、**雪天、夜间** | **Oculii Eagle 4D 雷达**（15Hz，5k–20k 点/帧）+ **双目 RGB** + 128 线 LiDAR + **Xsens IMU** + 轮速 | 90,864 帧 4D 雷达 + 98,786 对双目图 + 121 万帧 IMU，51.6 km | **极度契合！** 原生包含**校园人工造烟雾 + 夜间 + 雪天 + 双目相机 + 4D 雷达 + IMU**，可直接测试视觉在真实烟雾下的门控衰减与 IMU 稳像！ | [官网](https://mscrad4r.github.io/home/) |
| **ColoRadar** *(IJRR'22)* | **手持移动采集**（步态起伏动态最接近行走机器人！）；**室内走廊、矿洞、室外河道小路** | **TI MMWCAS-RF-EVM（级联 4D，最大 15m）+ TI AWR1843** + 64 线 LiDAR + **300Hz IMU** | 52 个序列（145 分钟），同时提供原始 ADC、3D 热力图与点云 + 真值位姿 | 无 RGB 相机，但**传感器型号与短距 15m 范围和你的行走机器人几乎一致**，极适合离线验证 **IMU Pitch/Roll 水平稳像**与室内多径杂波滤波！ | [官网](https://arpg.colorado.edu/coloradar/) |
| **NTU4DRadLM** *(ITSC'23)* | 手推车/机器人 + 车辆校园多场景 | **Oculii Eagle 4D 雷达** + **热红外相机** + LiDAR + IMU | 17.6 km，85 分钟，**~50 GB** | 含机器人低速移动视角与 4D 雷达-IMU 标定范例，适合参考多帧累积与里程计补偿 | [GitHub](https://github.com/junzhang2016/NTU4DRadLM) |

---

## 4. 第三类：恶劣天气与路面通行性纯视觉数据集

此类数据集体积小、下载门槛极低，用于解决主 4D 雷达数据集**缺乏路面材质/干湿分割标注**以及**验证视觉质量分支在真实恶劣天气下泛化性**两大问题：

| 数据集 | 核心定位 | 规模与标注详情 | 体积 | 精确用法 | 官方链接 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **ACDC** *(ETH Zurich, ICCV'21)* | **恶劣天气语义分割与不确定性基准** | **8,012 张图**（4,006 恶劣图均分于**雾/夜/雨/雪** + 4,006 对应晴天图），5,509 张全景像素标注；**最关键：官方提供逐像素“清晰 vs 不确定退化区域”二值掩码！** | **~8 GB** | **王牌数据集！** 直接用官方的“不确定性掩码”在真实雾/夜/雨/雪图像上定量评测你网络的视觉可靠性输出 $\hat{q}_{\text{vis}}$！ | [官网](https://acdc.vision.ee.ethz.ch/) |
| **RSCD** *(清华大学)* | **路面状况精细分类（材质+干湿+平整度）** | **100 万张**路面图像块（`360×240 px`），**27 个组合类别**：4 材质（沥青/水泥/**碎石/泥土**）× 3 干湿（干燥/潮湿/**积水**）× 3 平整度（平滑/轻微/严重破损）+ 冰雪 | HuggingFace 直接下（可抽样几 GB） | 训练轻量路面分类/分割教师模型，为 VoD / 自采机器人数据自动生成**干燥/积水/碎石/坑洼伪标签** | [官网](https://thu-rsxd.com/rscd/) / [HuggingFace](https://huggingface.co/datasets/rezzzq/RSCD-1million) |
| **ORFD** & **ORAD-3D** *(ICRA'26)* | **非结构化/越野可通行区域检测** | ORFD 含 **12,198 对**同步 RGB + LiDAR（多天气/多地形可通行区域分割）；ORAD-3D 进一步扩展复杂越野语义与 3D 标注 | ~10–25 GB | 强化实体行走机器人在户外泥地、草地、碎石、非铺装路面的可通行区域分割能力 | [ORFD GitHub](https://github.com/chaytonmin/Off-Road-Freespace-Detection) / [ORAD-3D](https://github.com/chaytonmin/ORAD-3D-Dataset-For-Off-Road-AD) |
| **RELLIS-3D** | 越野机器人多模态语义分割 | 德州农工校园越野机器人采集，RGB + LiDAR 20 类越野像素语义（含水洼、泥地、碎石、灌木） | ~15–25 GB | 四足机器狗户外非结构化通行性预训练参考 | 学术公开（附于越野调研库） |
| **ExDark** *(CVIU'19)* | **真实低照度/极暗目标检测** | **7,363 张**真实弱光图，覆盖 **10 个暗度等级**（从微光到极暗），12 类目标 2D 框 | **< 2 GB** | 零成本验证视觉质量门控 $\hat{q}_{\text{vis}}$ 在 10 级真实暗光下的单调衰减曲线 | [GitHub](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) |
| **DAWN / RTTS** | 真实浓雾/沙尘/雨雪街景目标检测 | DAWN 含 **1,000 张**（雾/雨/雪/沙尘）；RTTS 含 **4,322 张**真实浓雾街景 | **< 2 GB** | 验证雾天物理退化特征与真实浓雾的一致性 | Kaggle (DAWN) / RESIDE (RTTS) |

---

## 5. 第四类：自然语言指令与具身导航数据集

由于本课题采用**冻结大模型（LLM-to-Costmap）**策略，自然语言端**无需大规模训练语料**，只需少量公开数据集做参照评测 + 自建面向恶劣路况的评测指令集：

| 数据集 / 基准 | 底层传感器与场景 | 规模与标注 | 体量 | 在本课题中的定位 | 官方链接 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Talk2Car** & **Talk2Car-Destination / Trajectory** | 基于 **nuScenes**（**含相机 + 3D 毫米波雷达** + LiDAR + 语义地图） | **11,959 条**真实自由自然语言控制指令，含目标接地框、物理目的地坐标与轨迹 | 完整 nuScenes 需 300GB+；**`Talk2CarSlim` 仅 < 2 GB！** | 可用 `< 2 GB` 的 `Talk2CarSlim` 或 `Talk2Car-Destination` 测试 LLM 自然语言解析与目标接地准确率，作为公开语言基准参照 | [Talk2Car](https://github.com/talk2car/Talk2Car) / [Destination](https://github.com/ThierryDeruyttere/Talk2Car-Destination) |
| **自建 `AW-LN Bench`** *(本课题提出)* | 针对实体行走机器人 + 5 类路面 + 恶劣天气 | **80 条中英双语分层指令**（L1 基础运动 / L2 动态避障 / L3 路面与足式步态 / L4 浓雾急停复合） | < 1 MB（随论文开源） | **论文 Table IV / V / VI 核心评测集**：评测离线规则 vs Qwen2.5-7B vs API 槽位准确率，以及实机闭环 SR/CR/SPL | 本项目扩展编写 |
| **自采 `RealWalk-4D`** *(实体行走机器人)* | 实体四足/双足机器人 + 4D 雷达 + 全局快门 RGB + 200Hz IMU | 约 **2,000–3,000 同步帧**（覆盖晴天/暗室/舞台造雾/强逆光/积水/碎石/坑洼） | ~15–20 GB | 消除“车载 1.5m 高视角”与“行走机器人 0.5m 低视角”的域鸿沟，支撑实机微调与 Table VI 定量验证 | 实机 `rosbag2` 录制 |

---

## 6. 推荐的“最小成本最高产出”论文数据集组合方案

综合考虑**审稿认可度、下载难度、硬盘空间（总计 < 150 GB）与单卡 4090 训练效率**，给出最务实的 **“3+2+1” 黄金组合**：

1. **主融合感知实验（核心 3 件套，支撑 Table I & II）**：
   * **必选 1：`View-of-Delft (VoD)`（~20 GB）** —— 4D 雷达-视觉融合最权威的短距城市基准，自带双目 RGB + ZF 4D 雷达 + IMU，和 RCFusion / LXL / RCBEVDet 正面硬刚；并在其验证集上生成 **`VoD-C` 6 类退化基准**。
   * **必选 2：`S2R-Bench`（~78 GB，Figshare 免审批直下）** —— 同步含双 4D 雷达 + RGB，原生区分**晴天（S2R-C）、真实恶劣异常（S2R-R）、合成退化（S2R-S）**，完美弥补 TJ4DRadSet 目前不公开图像的遗憾！
   * **强力补充：`MSC-RAD4R`（选下校园人工烟雾 & 夜间序列，~10–15 GB）** —— 直接展示双目 RGB + 4D 雷达 + IMU 在**真实校园人工烟雾与夜间**下的跨模态门控热力图定性与定量结果（视觉冲击力极强）。
2. **路面通行性与视觉质量验证（轻量 2 件套，共 ~12 GB）**：
   * **`ACDC`（~8 GB）** —— 用其自带的**像素级不确定性掩码**定量验证 $\hat{q}_{\text{vis}}$ 在真实雾/夜/雨/雪图像上的准确度；
   * **`RSCD`（抽样 ~3 GB）+ `ORFD`（按需）** —— 预训练路面状态教师模型，给 VoD / 实机晴天帧自动打积水/碎石/干燥伪标签。
3. **实体行走机器人闭环与语言基准（1 套实机 + 80 条指令）**：
   * **`RealWalk-4D`（实机自采 ~2,500 帧）+ `AW-LN Bench`（80 条分层指令）** —— 支撑论文 Section V 实体行走机器人暗室/造雾机/强逆光闭环实验与 Supplementary Video。

---

## 7. 下载申请实操顺序清单（第 1 周立即可办）

| 优先级 | 数据集 | 操作动作 | 预计耗时 | 注意事项 |
| :---: | :--- | :--- | :---: | :--- |
| **P0（今天立刻做）** | **View-of-Delft (VoD)** | 访问 [官网](https://intelligent-vehicles.org/datasets/view-of-delft/) 用高校 `.edu` 邮箱提交下载申请 | 审批 1–5 天，下载 < 1 小时 | 下载后重点核对 `radar_5frames` 与 `image_2` 目录 |
| **P0（今天立刻做）** | **S2R-Bench** | 通过论文内 Figshare 链接直接拉取 `S2R-C` / `S2R-R` | 免审批，按带宽数小时 | 注意分包校验 MD5 |
| **P0（今天立刻做）** | **ACDC + RSCD** | 访问 [ACDC 官网](https://acdc.vision.ee.ethz.ch/) 注册下载；从 [HuggingFace RSCD](https://huggingface.co/datasets/rezzzq/RSCD-1million) 抽样下载 | 当天完成 | ACDC 务必一并下载 `gt_uncertainty` 不确定性掩码 |
| **P1（第 1 周内）** | **MSC-RAD4R** | 访问 [官网](https://mscrad4r.github.io/home/) 仅挑选 **Campus Smoke（人工烟雾）与 Night** 序列下载 | 1 天 | 无需下全套 51.6 km，只取烟雾/雪夜精华片段 |
| **P2（按需申请）** | **TJ4DRadSet / K-Radar** | 若导师同意用导师高校邮箱发 NDA 申请 TJ4D（先邮件询问目前是否提供相机图像）；K-Radar 仅下 `Seq 1` 与 `Seq 58` 样例 | 1–2 周 | 切勿浪费硬盘下载 K-Radar 16TB 原始 4DRT |
| **P2（同步备选）** | **Talk2CarSlim + ExDark** | 从 GitHub 直接克隆下载（合计 < 4 GB） | 30 分钟 | 用于语言解析对照与 10 级真实暗光质量曲线测试 |
