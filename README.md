# 4D mmWave Radar + Vision Adaptive BEV Fusion & Natural-Language Robot Navigation (`radar4d_vision_nav`)

一套端到端的 **4D 毫米波雷达 + 视觉自适应 BEV 融合感知与自然语言具身控制** 系统，重点针对**暗光、浓雾、强逆光眩光、镜头遮挡/失效**等视觉退化场景，面向**差速小车 / 四足机器狗**的复杂路况识别（3D 障碍物 + 5 类路面通行状况）与自然语言指令导航。

---

## 核心算法创新：QAG-Fusion（质量感知自适应门控跨模态融合）

传统简单拼接融合（`Naive Concat`）在恶劣环境下存在致命缺陷：当视觉镜头遭遇浓雾、极暗或强眩光时，图像分支会输出**高幅值错误特征**，反而污染原本精确的 4D 毫米波雷达特征。

本项目设计的 **Quality-Aware Adaptive Gated Fusion (`QualityAwareGatedFusion`)** 包含 4 个核心机制：
1. **几何精确对齐的视角提升（Perspective-to-BEV）**：基于标定内外参 `K`、`T_ego_to_cam`，在多高度锚点 $z_k \in \{0.0, 0.35, 0.75, 1.25\}\,\text{m}$ 上将图像语义特征与物理视觉质量线索（局部亮度、梯度对比度、过曝眩光比、局部纹理方差）投影到统一 BEV 网格，并生成精确的相机视场掩码 $M_{fov}$。
2. **4D 毫米波雷达 Pillar 编码（含高度维 $z$ 与多普勒 $v_r$）**：
   - 先做自车运动多普勒补偿 $v_{comp} = v_r + \mathbf{v}_{ego} \cdot \hat{\mathbf{u}}_p$，分离静态路障与动态行人/车辆；
   - 结合 PointPillars PFN 点级特征与 12 通道 BEV 统计特征（占用、密度、平均/最大/最小高度 $z$、高度标准差、多普勒速度、RCS、SNR），利用 4D 雷达独有的**高度维 $z$** 识别坑洼/台阶（负 $z$）、碎石漫反射与站立障碍物。
3. **显式空间可靠性估计 + 退化安全门控**：
   - 预测逐网格视觉可靠性图 $\hat{q}_{vis} \in [0, 1]^{H \times W}$（训练时由辅助可见度损失显式监督）和雷达可靠性图 $\hat{q}_{rad}$；
   - 在门控融合与跨模态交互残差前先用 $\hat{q}_{vis}$ 衰减退化视觉特征：
     $$F_{fused} = \text{Refine}\Big(\alpha_{vis} (\hat{q}_{vis} F_{vis}) + \alpha_{rad} F_{rad} + \hat{q}_{vis}\Psi_{cross}([\hat{q}_{vis} F_{vis}, F_{rad}])\Big)$$
   - 配合训练期的 **Stochastic Modality Dropout（随机模态丢弃）**，当视觉严重退化甚至完全黑屏失效时，系统自动将 $\alpha_{vis} \to 0$、$\alpha_{rad} \to 1$，无缝退化为全天候 4D 雷达感知。
4. **多任务 BEV 输出 + 自然语言快慢双系统控制**：
   - 联合输出 **3D/BEV 障碍物检测**（CenterNet 风格热力图 + 偏移 + 3D 尺寸 + 速度）和 **5 类路面状况语义分割**（干燥可通行、积水湿滑、碎石颠簸、坑洼台阶、障碍物占用）；
   - 自然语言指令解析器（支持离线中英文解析 + 可插拔 OpenAI 兼容 LLM API）$\to$ BEV 通行代价地图 $\to$ A* 全局路径 + DWA 局部轨迹优化 + 独立 4D 雷达紧急制动保护罩；
   - 统一控制层支持**差速小车**（轮速 + `/cmd_vel`）和**四足机器狗**（根据前方融合路面状况自动切换 `TROT_NORMAL` / `TROT_CAUTIOUS` / `HIGH_STEP_ROUGH` / `HIGH_STEP_CLIMB` / `SLIP_GUARD_WALK` 步态）。

---

## 目录结构

```text
radar4d_vision_nav/
├── configs/default.yaml                 # BEV 网格、相机标定、4D 雷达、模型与规划配置
├── radar4d_nav/
│   ├── geometry/calibration.py          # Ego/4D-Radar <-> Camera <-> BEV 精确几何标定与投影
│   ├── data/
│   │   ├── degradation.py               # 物理视觉退化引擎（暗光、Koschmieder 浓雾、眩光、模糊、遮挡）
│   │   ├── radar4d_processing.py        # 多普勒自车补偿、杂波滤波、多帧累积、BEV 柱状体素化
│   │   ├── synthetic_env.py             # 几何对齐的多模态 4D 雷达 + RGB + 5 类路面仿真器
│   │   └── dataset.py                   # 合成基准 Dataset + VoD / TJ4DRadSet 真实 4D 雷达适配器
│   ├── models/
│   │   ├── vision_encoder.py            # 轻量多尺度 CNN + 多高度 BEV 视角提升
│   │   ├── radar4d_encoder.py           # 4D Radar PointPillars PFN + 多尺度 BEV 编码器
│   │   ├── adaptive_fusion.py           # 核心创新：QAG-Fusion 与 NaiveConcatFusion 基线
│   │   ├── heads.py                     # 多任务 BEV 检测与 5 类路面分割头 + NMS 解码器
│   │   └── fusion_net.py                # 统一网络（支持 4 种消融模式与模态丢弃）
│   ├── training/
│   │   ├── losses.py                    # CenterNet Focal + Masked L1 + Weighted CE/Dice + 质量辅助损失
│   │   ├── metrics.py                   # BEV 检测 F1/MAE、5 类路面 mIoU、门控权重统计
│   │   └── trainer.py                   # 训练与最佳权重保存
│   ├── planning/
│   │   ├── nl_parser.py                 # 中英文自然语言指令解析（离线规则 + LLM API 可选）
│   │   ├── planner.py                   # BEV 代价地图 + A* + DWA + 独立 4D 雷达急停安全罩
│   │   ├── controller.py                # 差速小车 & 自适应步态四足机器狗控制器
│   │   └── ros2_bridge.py               # ROS 2 Humble/Jazzy 实机/仿真部署节点
│   └── visualization/visualizer.py      # 消融鲁棒性曲线、多模态对比图、闭环导航轨迹图
├── scripts/
│   ├── train_and_ablate.py              # 一键训练 4 组消融模型 + 6 种恶劣环境压力测试
│   ├── run_nl_navigation_demo.py        # 浓雾暗光 / 强眩光闭环自然语言导航对比演示
│   └── export_onnx.py                   # 导出 TorchScript 边缘部署模型与延迟测速
└── tests/test_pipeline.py               # 端到端单元测试
```

---

## 快速运行

```bash
# 1. 安装依赖与本地可编辑包
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. 运行端到端单元测试
pytest -v

# 3. 训练 4 组消融模型并执行 6 种恶劣环境评估（生成 outputs/ablation_results.json 与图表）
python3 scripts/train_and_ablate.py

# 4. 运行自然语言闭环导航演示（对比 QAG-Fusion 与 Vision-Only 在浓雾暗光下的表现）
python3 scripts/run_nl_navigation_demo.py

# 5. 导出边缘端 TorchScript 模型并测量单帧推理延迟
python3 scripts/export_onnx.py
```

---

## 接入真实 4D 毫米波雷达数据集与 ROS 2 实机部署

1. **真实数据集接入（View-of-Delft / TJ4DRadSet）**：
   直接使用 `radar4d_nav.data.Real4DRadarKITTIAdapter(root_dir="/path/to/vod", dataset_format="vod")`（或 `dataset_format="tj4dradset"`），并将 `configs/default.yaml` 中的相机内参/外参与 BEV 分辨率替换为实际标定值，在 GPU 上增大 `feat_dim`（如 64）与 `grid_h/grid_w`（如 128×128）即可训练。
2. **自然语言接入大模型 API**：
   设置环境变量 `OPENAI_API_KEY`（以及可选 `OPENAI_BASE_URL`、`OPENAI_MODEL`，兼容 Qwen / DeepSeek / OpenAI / 本地 vLLM），`NaturalLanguageCommandParser` 将自动走大模型 JSON 解析，断网时无缝回退到本地规则解析。
3. **ROS 2 实机 / Gazebo 部署**：
   在已 source ROS 2 环境的机器狗/小车（如 Jetson Orin + 4D 雷达 + USB/CSI 相机）上实例化 `radar4d_nav.planning.ros2_bridge.Radar4DVisionNavNode`，订阅 `/camera/image_raw`、`/radar4d/points`、`/nl_command`，以 10Hz 发布 `/cmd_vel` 与 `/quadruped/gait_mode`。

---

## 实测基准结果（4 组消融模型 × 6 种恶劣环境）

| 模型 | Clean (F1 / mIoU) | Night (0.88) | Dense Fog (0.90) | Strong Glare (0.92) | Fog+Night (0.95) | Cam Blackout |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vision_only` | 0.706 / 0.390 | 0.050 / 0.191 | 0.419 / 0.285 | 0.151 / 0.208 | 0.006 / 0.176 | 0.000 / 0.174 |
| `radar_only` | 0.971 / 0.556 | 0.971 / 0.556 | 0.971 / 0.556 | 0.971 / 0.556 | 0.971 / 0.556 | 0.971 / 0.556 |
| `naive_concat` | 0.974 / 0.616 | 0.969 / 0.569 | 0.970 / 0.576 | 0.972 / 0.562 | 0.969 / 0.564 | 0.969 / 0.564 |
| **`adaptive_gated` (QAG-Fusion)** | **0.980 / 0.601** | **0.969 / 0.549** | **0.969 / 0.551** | **0.970 / 0.550** | **0.969 / 0.549** | **0.969 / 0.549** |

* **自适应门控行为**：`QAG-Fusion` 预测的视觉可靠性 $q_{vis}$ 从正常日间的 `0.584` 自动降至浓雾/暗光/黑屏时的 `0.121–0.158`，对应视觉门控权重 $\alpha_{vis}$ 从 `0.314` 自动衰减到 `0.131`，4D 雷达权重 $\alpha_{rad}$ 自动升至 `0.869`。
* **边缘部署速度**：TorchScript 导出精度误差 `0.00e+00`，纯 CPU 单帧推理延迟 **`16.19 ms` (`61.8 Hz`)**。
* **自然语言闭环导航（极暗浓雾）**：`QAG-Fusion` 驱动四足机器狗 **0 碰撞**完成 12.5m 靠右避障任务（并在碎石区自动切换 `HIGH_STEP_ROUGH` 步态）；同条件下 `vision_only` 发生 **8 步碰撞**。
