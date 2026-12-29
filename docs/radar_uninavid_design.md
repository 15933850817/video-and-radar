# Radar-Uni-NaVid：基于 4D 毫米波雷达引导稀疏视觉注意力的 Uni-NaVid 改造方案

> **适用项目**：`radar4d_vision_nav`（DJI RoboMaster Type A 麦轮小车 + 树莓派 4B/5 + TI IWR6843 60 GHz 4D 毫米波雷达 + 全局快门 RGB 相机）  
> **基准模型**：Uni-NaVid（*RSS 2025*, [arXiv:2412.06224](https://arxiv.org/abs/2412.06224)）  
> **目标**：在不重训大模型的前提下，将 4D 毫米波雷达物理先验接入 Uni-NaVid，实现**视觉 Token 大幅裁剪（降算力/降延迟）**与**暗光、浓雾、眩光、镜头遮挡下的全天候鲁棒导航**。

---

## 1. 原版 Uni-NaVid 网络结构与瓶颈分析

### 1.1 原版数据流

原版 Uni-NaVid 仅接收单目第一视角 RGB 视频流 $\mathcal{O}_T = \{x_1, \dots, x_T\}$ 与自然语言指令 $I$，由三大核心模块组成：

1. **视觉编码器（EVA-CLIP）**：将每帧 RGB 编码为 $16 \times 16 = 256$ 个 Patch Token，$X_t \in \mathbb{R}^{256 \times C}$。
2. **在线视觉 Token 合并（Online Visual Token Merging）**：
   - **当前帧** $X_{\text{curr}}$：空间均匀 `GridPool`（$\alpha_{\text{curr}} = 2$）$\rightarrow$ **`64` tokens**；
   - **短期记忆** $X_{\text{short}}$（近 64 帧）：`GridPool`（$\alpha_{\text{short}} = 8$）$\rightarrow$ **`4` tokens/帧**；
   - **长期记忆** $X_{\text{long}}$（更早历史）：`GridPool`（$\alpha_{\text{long}} = 16$）$\rightarrow$ **`1` token/帧**，并对相邻余弦相似度 $> 0.95$ 的帧做加权合并，将历史长度压至 $M \ll T - B - 1$。
3. **跨模态对齐与 LLM 前瞻预测**：
   - 经 **2 层 MLP 投影器** $P_V(\cdot)$ 映射到语言空间，按 `[Long] [Short] [Curr] <NAV> [Instruction]` 拼接送入 **Vicuna-7B**；
   - 一次推理直接输出未来 **4 步**离散动作（`FORWARD 25 cm` / `TURN-LEFT 30°` / `TURN-RIGHT 30°` / `STOP`），在远程 A100 上约 `0.2 s`（**5 Hz**）异步执行。

### 1.2 原版存在的三大痛点

| 痛点 | 根因 | 4D 毫米波雷达的对应价值 |
| :--- | :--- | :--- |
| **视觉 Token 冗余、算力高** | 均匀 `GridPool` 对墙面、天花板、远景和真实障碍物一视同仁 | 雷达点云提供稀疏物理锚点，优先保留障碍物与动态目标区域 Token |
| **恶劣环境与视觉退化脆弱** | 纯 RGB 输入在暗光、浓雾、强逆光或轻微扰动下失效 | 60 GHz 雷达穿透雾/暗光/眩光，提供稳定的距离、高度 $z$ 与多普勒速度 $v_r$ |
| **训练与部署门槛极高** | 原版全量微调用 40×H800（1400 GPU 小时） | 冻结 EVA-CLIP 与 Vicuna-7B，仅训轻量雷达分支 + LoRA，单卡即可完成 |

---

## 2. 核心改造架构（Radar-Uni-NaVid）

整体采用 **3 处微创改动**，不破坏原版预训练知识：

```mermaid
flowchart LR
    RGB["单目 RGB 视频帧 x_t"] --> EVA["EVA-CLIP (冻结)<br/>256 Patch Tokens (16x16)"]
    R4D["TI IWR6843 4D 雷达<br/>(N x 6: x,y,z,v_r,RCS,SNR)"] --> PROJ["标定投影 K * T_r2c<br/>计算 Patch 物理显著性 S_rad"]
    RGB --> QNET["视觉质量线索 q_vis<br/>(亮度/对比度/过曝/方差)"]
    R4D --> RENC["Radar4DPillarEncoder<br/>轻量 BEV 柱状编码"]

    EVA --> SEL["改动 1: 雷达引导稀疏筛选<br/>Top-K 雷达锚点 + 全局语义保底<br/>+ q_vis 退化衰减 (20~32 tok)"]
    PROJ --> SEL
    QNET --> SEL

    SEL --> MEM["在线时序记忆合并<br/>(长期 + 短期 + 当前)"]
    MEM --> MLPV["MLP 投影器 P_V (2-Layer)"]

    RENC --> RPOOL["改动 2: 扇区池化 + MLP P_R<br/>4~8 个紧凑 <RADAR> Tokens"]

    TXT["自然语言指令 I"] --> TOK["Tokenizer + <NAV>"]

    MLPV --> CAT["序列拼接<br/>[Long][Short][Curr_Guided]<br/><RADAR>[Radar]<NAV>[Inst]"]
    RPOOL --> CAT
    TOK --> CAT

    CAT --> LLM["改动 3: Vicuna-7B<br/>(主干冻结 + LoRA r=8/16)"]
    LLM --> ACT["4 步前瞻动作 / 航点<br/>(远程 GPU 5 Hz)"]
    ACT --> PI["树莓派车端安全闭环 (15~30 Hz)<br/>1.15m 雷达急停罩 + q_vis 限速<br/>+ 麦轮防打滑控制 + STM32 看门狗"]
```

---

### 改动 1：用「雷达引导稀疏 Token 筛选」替换均匀 `GridPool`

针对当前帧 $X_t \in \mathbb{R}^{256 \times C}$（对应 $16 \times 16$ 空间网格）：

1. **4D 雷达投影与物理打分**：
   通过相机内参 $K$ 与外参 $T_{\text{radar}\to\text{cam}}$ 将每帧雷达点 $[x, y, z, v_r, \text{RCS}, \text{SNR}]$ 投影到 $16 \times 16$ Patch 网格，对每个 Patch $p$ 计算物理显著性分数：
   $$S_{\text{rad}}(p) = w_1 \cdot \widetilde{\text{SNR}}_p + w_2 \cdot \frac{1}{\max(d_p, 0.5)} + w_3 \cdot |v_{r,p}| + w_4 \cdot \mathbb{I}(z_p \in [z_{\min}, z_{\max}])$$
2. **双路保底策略（防止剪掉无雷达回波的语义目标）**：
   - **雷达锚定局部 Token（主，~75%，16–24 个）**：按 $S_{\text{rad}}(p)$ 选取 Top-$K$ Patch，直接保留高分辨率 EVA-CLIP 特征，精准锁定障碍物与动态行人；
   - **全局语义保底 Token（辅，~25%，4–8 个）**：对全图做一次极粗 `2×2`（4 个）网格池化摘要，确保路牌、门框、积水等全局线索不丢失。
3. **质量门控动态衰减**：
   结合视觉物理质量估计 $q_{\text{vis}} \in [0, 1]$（亮度、梯度对比度、过曝眩光比、纹理方差）：
   $$\tilde{X}_{\text{curr}} = q_{\text{vis}} \odot X_{\text{curr\_guided}}$$
   当暗光、浓雾或镜头黑屏（$q_{\text{vis}} \to 0$）时，自动衰减退化视觉特征并进一步缩减视觉 Token 数量，防止噪声污染 LLM 注意力。

---

### 改动 2：在 LLM 序列中注入紧凑 `<RADAR>` Token

当视觉完全失效时，LLM 仍需直接获知前方几何与运动状态：

1. 复用现有轻量 `Radar4DPillarEncoder`（`radar4d_nav/models/radar4d_encoder.py`）提取 4D 雷达 BEV 特征图 $F_{\text{rad}} \in \mathbb{R}^{C_r \times H \times W}$；
2. 将 BEV 按空间扇区（如 `2×4`：近/远 × 左/中左/中右/右）池化为 **`4–8` 个雷达特征向量**，经 2 层 MLP 投影器 $P_R(\cdot)$ 对齐至 LLM 隐藏维度，得到 $E^R_t \in \mathbb{R}^{N_r \times D}$；
3. 更新 LLM 输入序列模板：
   ```text
   原版: [Long] [Short] [Curr (64)] <NAV> [Instruction]
   改后: [Long] [Short] [Curr_Guided (20~32)] <RADAR> [Radar (4~8)] <NAV> [Instruction]
   ```

---

### 改动 3：低成本两阶段训练策略（单卡 3090/4090 可跑）

| 参数组 | 是否冻结 | 参数量级 | 说明 |
| :--- | :---: | :---: | :--- |
| `EVA-CLIP` 视觉主干 | **冻结** | ~300M | 保留开放世界视觉语义 |
| `Vicuna-7B` 主干权重 | **冻结** | 7B | 保留语言理解与原导航先验 |
| `Radar4DPillarEncoder` + `P_R` | **训练** | ~1–3M | 学习 4D 雷达几何/速度到语言空间的映射 |
| `RadarGuidedTokenSelector` + `q_vis` | **训练** | ~0.5M | 学习雷达物理打分权重与质量门控 |
| `Vicuna-7B` LoRA (`q_proj, v_proj`) | **训练** | ~8–16M (`r=8/16`) | 适配 `<RADAR>` Token 与变长视觉序列 |

- **阶段 A（特征对齐与感知验证）**：先在已下载的 **S2R-Bench / S2R-R** 公开集上单独验证 `RadarGuidedTokenSelector` + `QAG-Fusion++`，记录 Token 保留率（`100% / 50% / 25% / 10%`）与 BEV AP、FLOPs、树莓派延迟曲线。
- **阶段 B（退化增强 + LoRA 微调）**：在训练数据中在线注入 `radar4d_nav/data/degradation.py` 的**浓雾 / 暗光 / 眩光 / 黑屏**退化，并加入 **20%–30% 随机视觉模态丢弃（Modality Dropout）**，强迫模型在视觉坏掉时学会真正依赖 `<RADAR>` Token 做导航决策。

---

## 3. 树莓派 + 麦轮小车端边异步部署架构

1. **上位机 GPU 端（笔记本 / 局域网 RTX 3090/4090，~5 Hz）**：
   - 接收车端上传的**雷达筛选后紧凑特征**与 `<RADAR>` Token（Token 裁剪同步节省 Wi-Fi 带宽）；
   - 运行改造后的 `Radar-Uni-NaVid`，输出高层 4 步动作或中层航点 `(dx, dy, yaw)`。
2. **树莓派 4B/5 车端（15–30 Hz 硬实时兜底）**：
   - 运行 `scripts/run_ugv_raspberry_pi.py`：
     - TI IWR6843（`configs/iwr6843_ugv_short_range_4d.cfg`）TLV1+7 解析 + IMU 姿态稳定 + SE(2) 多帧累积；
     - 独立 **1.15 m 4D 雷达急停保护罩**（绕过视觉与网络，防断网/大模型幻觉撞车）；
     - **不确定性安全覆盖**：当 $q_{\text{vis}}$ 低（雷达盲于镜面水坑）时自动切换 `MECANUM_SLIP_SAFE` 限速降侧移；
     - 通过 CRC16 19 字节串口帧下发给 DJI RoboMaster A 型板（`firmware/robomaster_type_a/rm_a_uart_bridge.h`，300 ms 看门狗 + DR16 遥控最高优先级）。

---

## 4. 论文实验设计与消融规划

### 4.1 公开集定量主实验（S2R-Bench + S2R-R 零样本 8 天气）
- **基线对比**：`Vision Only` / `4D Radar Only` / `Naive Concat` / `QAG-Fusion++` / `Radar-Guided Sparse Attention + QAG-Fusion++`。
- **核心指标**：Clean BEV `AP_R40`、S2R-R 8 种真实天气（雾/雨/小雪/中雪/强光/模糊/隧道/错位）零样本 `AP_R40`、`mRS`（鲁棒性比值）、**尾部失败率**（呼应 InsightPro 开放问题 `P0444`）。

### 4.2 视觉 Token 裁剪效率–精度消融（核心卖点）
1. **保留率曲线**：Token 保留率 `100% / 50% / 25% / 10%` 下的精度、FLOPs 与树莓派 CPU 推理延迟（ms / Hz）；
2. **筛选策略对比**：
   - 全量视觉注意力（100%）
   - 随机 Token 裁剪
   - 纯视觉注意力裁剪（雾/眩光下易跑偏）
   - 纯雷达引导裁剪（易漏无回波语义目标）
   - **雷达引导 + 全局语义保底 + $q_{\text{vis}}$ 门控（完整方案）**

### 4.3 实车小规模闭环验证（无需人工标注 3D 框）
- 在走廊/车库/校园跑 **10–20 条自然语言指令**，覆盖正常光照、关灯暗光、手电强逆光、模拟积水与动态行人；
- 统计对比：**导航成功率、碰撞次数、端到端延迟、Token 节省比例、安全覆盖触发率**，并录制对比演示视频作为论文补充材料。

---

## 5. 下一步执行顺序

1. **代码原型**：在 `radar4d_nav/models/` 中新增可插拔的 `RadarGuidedTokenSelector`，在 S2R-Bench 上跑通 Token 裁剪对照实验；
2. **GPU 正式训练**：在单卡 RTX 3090/4090 上以 `resnet18` + 高分辨率（`180×320`）跑出公开集正式主表与消融表；
3. **接入 Uni-NaVid 开源代码**：定位其 `encode_images()` 与 `online_token_merging()`，插入雷达筛选与 `<RADAR>` Token 分支做 LoRA 适配；
4. **实车联调**：完成 RoboMaster A 型车体轮径/轴距/电机极性架空测试与 IWR6843 外参标定，录制闭环对比实验。
