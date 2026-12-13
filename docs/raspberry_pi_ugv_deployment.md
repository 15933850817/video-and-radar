# 树莓派 + TI IWR6843 + DJI RoboMaster A 型板麦轮小车实机联调部署手册

本手册面向已定型的实体研究平台：**Raspberry Pi 4B / 5（无 GPU，ARM64 CPU）+ TI IWR6843 (60 GHz 4D 雷达) + 全局快门 USB 相机 + DJI RoboMaster 开发板 A 型 (`DB8548`, STM32F427IIH6) + 四轮 X 型麦克纳姆轮（4×M3508/C620）**。

---

## 1. 硬件接线与电源隔离规范（严防烧板与雷达噪声）

| 子系统 | 接口与线序 | 供电要求与避坑要点 |
| :--- | :--- | :--- |
| **DJI RoboMaster A 板 (`DB8548`)** | • `CAN1` → 4×C620 电调（ID `0x201`–`0x204`：FL/FR/RL/RR）<br>• `DBUS` → DJI DR16 遥控器接收机（**最高优先级硬急停**）<br>• `USART6` (TX/RX/GND, 3.3V TTL) ↔ 树莓派 GPIO UART | 24V 6S LiPo 电池直供底盘电机；板载 **MPU6500 IMU** 直接解算底盘 `pitch/roll/yaw` 经串口回传，无需外置 IMU |
| **树莓派 4B / 5** | • `GPIO14 (TXD0)` → A 板 `RX`<br>• `GPIO15 (RXD0)` ← A 板 `TX`<br>• `GND` ↔ A 板 `GND`（**共地不共 5V**）<br>• USB3 口 1 → TI IWR6843（自动枚举双串口）<br>• USB3 口 2 → 全局快门 RGB 相机 | **严禁使用廉价非隔离降压模块与电机并联！** 请用**独立低纹波隔离 DC-DC（24V → 5V / 5A）** 给树莓派与雷达供电（Pi 5 需真 5V/5A） |
| **TI IWR6843 (60 GHz 4D 雷达)** | USB 连接树莓派后枚举 2 个串口：<br>• CFG 配置口：`/dev/ttyUSB0`（`115200 bps`）<br>• DATA 数据口：`/dev/ttyUSB1`（`921600 bps`） | 共基板刚性安装于车头高 `0.35–0.45 m`、同步下倾 `5°–8°`；**雷达天线正前方严禁任何金属或导电碳纤维遮挡** |
| **全局快门 USB 相机** | USB3.0 直连树莓派 (`/dev/video0`) | 建议在暗光/强逆光实验时关闭自动曝光（固定手动曝光与增益），防止画面亮度漂移 |

---

## 2. 树莓派 64-bit OS 环境安装与串口配置

1. **开启树莓派硬件串口并关闭串口终端占用**：
   ```bash
   sudo raspi-config
   # Interface Options -> Serial Port -> Login shell over serial: No -> Serial hardware enabled: Yes
   sudo usermod -aG dialout,video $USER
   sudo reboot
   ```
2. **安装精简无 GPU 运行环境（ARM64 树莓派专用，无需 CUDA）**：
   ```bash
   python3 -m venv ~/ugv_env && source ~/ugv_env/bin/activate
   pip install --upgrade pip
   pip install numpy scipy pyyaml pyserial opencv-python-headless onnxruntime
   # 若需 TorchScript 备选后端再装 CPU PyTorch（仅用 ONNX Runtime 可不装 PyTorch，启动极快！）
   pip install -e /path/to/radar4d_vision_nav --no-deps
   ```
3. **固定 USB 串口别名（防止每次重启 `/dev/ttyUSB0/1` 互换）**：
   在 `/etc/udev/rules.d/99-ugv-sensors.rules` 中绑定 Silicon Labs CP2105（TI IWR6843 EVM 常见双串口芯片）接口编号：
   ```udev
   SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea70", ENV{ID_USB_INTERFACE_NUM}=="00", SYMLINK+="iwr6843_cfg", MODE="0666"
   SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea70", ENV{ID_USB_INTERFACE_NUM}=="01", SYMLINK+="iwr6843_data", MODE="0666"
   ```
   执行 `sudo udevadm control --reload-rules && sudo udevadm trigger` 生效。

---

## 3. STM32F427（RoboMaster A 板）固件集成要点

直接将仓库中的 [`firmware/robomaster_type_a/rm_a_uart_bridge.h`](../firmware/robomaster_type_a/rm_a_uart_bridge.h) 加入你的 STM32CubeMX / Keil / CLion 工程：
1. **接收任务（UART DMA 空闲中断）**：收到 19 字节帧后调用 `rm_validate_cmd_frame(&rx_cmd)`，校验通过即更新 `last_pi_ms = HAL_GetTick()`；
2. **1 kHz 底盘控制任务**：调用 `rm_arbitrate_chassis_cmd(rc_sw_state, now_ms, last_pi_ms, &pi_cmd, rc_vx, rc_vy, rc_wz, &rpm, &rc_ovr)`，内建 **三级硬仲裁**：
   - `rc_sw == 0`（DR16 拨杆下档或丢控）→ 全电机清零硬急停；
   - `rc_sw == 1`（中档）→ 人工遥控接管，忽略树莓派；
   - `rc_sw == 2`（上档）→ 树莓派自主控制，若 `e_stop == 1` 或 **超过 `300 ms` 未收到有效 CRC16 帧** 自动刹车归零！
3. **100–200 Hz 状态回传任务**：填充板载 MPU6500 AHRS 欧拉角（`pitch_rad, roll_rad, yaw_rad`）与 4 轮 M3508 正运动学里程计（`odom_vx, odom_vy, odom_wz`），调用 `rm_finalize_feedback_frame(&fb)` 后经 DMA 发给树莓派。

---

## 4. 模型导出与三步安全上车联调 SOP（先架空车轮！）

### 第一步：在开发机/树莓派导出边缘模型并测速
```bash
python3 scripts/export_raspberry_pi.py \
  --checkpoint outputs/checkpoints/qag_fusion_pp.pt \
  --out-dir outputs/raspberry_pi --threads 2
```
生成 `qag_fusion_pp_rpi.onnx`（推荐）与 `qag_fusion_pp_rpi_ts.pt`。

### 第二步：无硬件二进制协议在环自检（Dry-Run）
```bash
python3 scripts/run_ugv_raspberry_pi.py \
  --dry-run --backend onnx \
  --model-path outputs/raspberry_pi/qag_fusion_pp_rpi.onnx \
  --command "小车快速往前走12米，靠右绕过障碍物和积水"
```

### 第三步：实机三阶段安全测试（**严禁跳过阶段 A！**）
- **阶段 A（架空离地测试）**：将麦轮小车底盘垫高使 4 轮完全悬空；DR16 拨至上档，启动实机主程序：
  ```bash
  python3 scripts/run_ugv_raspberry_pi.py \
    --backend onnx \
    --model-path outputs/raspberry_pi/qag_fusion_pp_rpi.onnx \
    --radar-cfg-port /dev/iwr6843_cfg --radar-data-port /dev/iwr6843_data \
    --radar-cfg-file configs/iwr6843_ugv_short_range_4d.cfg \
    --chassis-port /dev/ttyAMA0 --chassis-baud 115200 \
    --camera-id 0 --command "小车往前走8米，注意避开积水和障碍"
  ```
  验证：① 手遮挡镜头时 `q_vis` 骤降、自动切入 `MECANUM_SLIP_SAFE` 限速；② 人站到车头 `1.0 m` 内瞬间触发 `EMERGENCY_BRAKE` 停转；③ 拨动 DR16 急停开关 100% 瞬间锁停；④ 拔掉串口线 `300 ms` 内自动停转。
- **阶段 B（三面角反射器 + 棋盘格联合标定）**：在车前 `2–8 m` 采 15–20 组位姿，更新 `configs/default.yaml` 中的相机内参与外参（重投影误差 `< 3–5 px`）。
- **阶段 C（走廊/地下车库落地闭环）**：依次完成 **S1 晴天 → S2 暗室 → S3 1500W 造雾机 → S4 强逆光 → S5 镜头遮挡** 实拍录像（DR16 遥控器全程拿在手中随时接管）。
