# 科研课题与论文规划综合报告

> **中文拟定题目**：面向恶劣视觉退化环境的 4D 毫米波雷达与视觉自适应 BEV 融合感知及自然语言具身导航研究  
> **英文拟定题目**：*Weather-Resilient 4D mmWave Radar–Vision Adaptive BEV Fusion for All-Weather Road Perception and Language-Guided Mobile Robot Navigation*  
> **推荐投稿目标**：IEEE RA-L（附带 ICRA/IROS 展示机会）、IEEE T-IV、IEEE T-ITS、IEEE TIM、ICRA / IROS  

完整图文版报告已同步保存在本项目的 `outputs/figures/`（对应图表：`ablation_robustness.png`、`multimodal_comparison.png`、`nl_nav_quadruped_fog_night.png`、`nl_nav_car_glare.png`）与本目录中。

## 1. 课题定位与结构比例
* **核心主线（85% 篇幅）**：恶劣视觉退化场景下的 4D 毫米波雷达与视觉自适应 BEV 融合感知（解决传感器非对称退化问题）。
* **应用验证（15% 篇幅）**：将融合 BEV 感知与 5 类路面通行分割接入自然语言引导的移动机器人导航（小车/四足机器狗），用闭环 0 碰撞结果证明感知收益。

## 2. 核心创新点（原型 QAG-Fusion -> 论文版 QAG-Fusion++）
1. **质量感知自适应门控（QAG-Fusion）**：显式估计空间视觉可靠性 $\hat{q}_{vis}$ 与雷达可靠性 $\hat{q}_{rad}$，在跨模态交互前对低可靠性视觉区域实施特征预衰减，阻断浓雾/暗光/眩光噪声污染 4D 雷达特征。
2. **4D 雷达高程引导与多任务通行性建模**：利用 4D 雷达高度维 $z$（负高程坑洼、碎石漫反射、站立障碍物）与视觉纹理（雷达镜面盲区积水）的互补性，联合预测 3D/BEV 障碍物与 5 类路面状况。
3. **无额外标注的自监督不确定性升级（QAG-Fusion++）**：面向 VoD / TJ4DRadSet / K-Radar 等无逐像素可见度真值的真实数据集，采用自监督异方差不确定性 + 4D 雷达稀疏深度引导提升 + 双向非对称门控（晴天视觉去雷达鬼影，恶劣天气雷达兜底视觉）。

## 3. 原型系统实测结果摘要
* **消融对比（Clean）**：`QAG-Fusion` 障碍物 F1 = **0.980**（全场最高），5 类路面 mIoU = **0.601**（较纯雷达 +4.5%，较纯视觉 +21.1%）。
* **极端退化（Night / Dense Fog / Strong Glare / Fog+Night / Cam Blackout）**：`vision_only` F1 跌至 **0.000–0.151**；`QAG-Fusion` 自动将视觉门控 $\alpha_{vis}$ 从 `0.314` 衰减至 `0.131`、雷达权重升至 `0.869`，稳定维持 **0.969 F1** 与 **0.19–0.20 m** 测距精度。
* **推理速度**：TorchScript 导出模型在纯 CPU 单帧延迟 **`16.19 ms`（`61.8 Hz`）**。
* **极暗浓雾闭环导航**：四足机器狗 **0 碰撞**完成 12.5 m 靠右避障任务并在碎石区自动切 `HIGH_STEP_ROUGH` 步态；同条件下 `vision_only` 发生 **8 步碰撞**。

## 4. 正式投稿实验规划（VoD / TJ4DRadSet / K-Radar）
* **Table I**：VoD 与 TJ4DRadSet（含 Night / Shiny 分组）主实验，对比 PointPillars-4D、SMURF、BEVDet、RCFusion、LXL、CRN、RCBEVDet。
* **Table II**：VoD-C（6 种退化 + 相机黑屏）与 K-Radar 恶劣天气鲁棒性基准（mAP & mRS）。
* **Table III**：逐项组件消融 + Jetson Orin 实测 FPS。
* **Table IV**：自然语言闭环导航对比（SR / Collisions / SPL）+ 演示视频。
