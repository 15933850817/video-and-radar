"""ROS 2 (Humble/Jazzy) Node Bridge for Real Robot Deployment (Car / Unitree Go2 / Gazebo).

Subscribes:
  - /camera/image_raw       (sensor_msgs/Image)
  - /radar4d/points         (sensor_msgs/PointCloud2 with x, y, z, v_r, rcs, snr)
  - /nl_command             (std_msgs/String)

Publishes:
  - /cmd_vel                (geometry_msgs/Twist)
  - /quadruped/gait_mode    (std_msgs/String)

Can be imported safely even when rclpy is not installed; execute directly inside a ROS 2 environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from radar4d_nav.data.degradation import compute_image_quality_cues
from radar4d_nav.data.radar4d_processing import (
    filter_4d_radar_clutter,
    stabilize_4d_radar_with_imu,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.planning.controller import (
    DifferentialCarController,
    MecanumCarController,
    QuadrupedController,
)
from radar4d_nav.planning.nl_parser import NaturalLanguageCommandParser, NavigationIntent
from radar4d_nav.planning.planner import plan_local_motion

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from sensor_msgs.msg import Image, Imu, PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import String

    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False
    Node = object  # type: ignore


class Radar4DVisionNavNode(Node):  # type: ignore
    """ROS 2 real-time inference & control node wrapping QAG-Fusion++ + NL planner."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        robot_type: str = "mecanum",
        fusion_mode: str = "qag_fusion_pp",
        device: str = "cpu",
    ) -> None:
        if not HAS_ROS2:
            raise RuntimeError(
                "ROS 2 (rclpy) is not installed in this Python environment. "
                "Source your ROS 2 setup.bash (e.g., /opt/ros/humble/setup.bash) to run this node."
            )
        super().__init__("radar4d_vision_nav_node")
        self.device = device
        self.bev_cfg = BEVGridConfig()
        self.cam_cfg = CameraCalibration()
        self.height_anchors = (0.0, 0.35, 0.75, 1.25)
        self.model = Radar4DVisionBEVNet(
            self.bev_cfg,
            self.cam_cfg,
            fusion_mode=fusion_mode,
            height_anchors=self.height_anchors,
        ).to(device)
        if checkpoint_path and Path(checkpoint_path).exists():
            self.model.load_state_dict(
                torch.load(checkpoint_path, map_location=device, weights_only=True)
            )
        self.model.eval()

        self.parser = NaturalLanguageCommandParser(default_robot=robot_type)
        self.intent: NavigationIntent = self.parser.parse("向前慢速前进8米", use_llm_if_available=False)
        self.car_ctrl = DifferentialCarController()
        self.mecanum_ctrl = MecanumCarController()
        self.dog_ctrl = QuadrupedController()

        self.latest_img: Optional[np.ndarray] = None
        self.latest_radar: Optional[np.ndarray] = None
        self.latest_pitch_rad: float = 0.0
        self.latest_roll_rad: float = 0.0

        self.create_subscription(Image, "/camera/image_raw", self._on_image, 5)
        self.create_subscription(PointCloud2, "/radar4d/points", self._on_radar, 5)
        self.create_subscription(Imu, "/imu/data", self._on_imu, 10)
        self.create_subscription(String, "/nl_command", self._on_nl_cmd, 5)

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.mode_pub = self.create_publisher(String, "/ugv/drive_mode", 10)
        self.create_timer(0.1, self._control_loop)  # 10 Hz real-time control
        self.get_logger().info(f"Radar4D + Vision {fusion_mode} Nav Node started ({robot_type}).")

    def _on_nl_cmd(self, msg) -> None:
        self.intent = self.parser.parse(msg.data)
        self.get_logger().info(f"Updated NL intent: {self.intent.to_dict()}")

    def _on_imu(self, msg) -> None:
        q = msg.orientation
        # Quaternion -> roll (X), pitch (Y) in ISO/ROS body frame
        sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        self.latest_roll_rad = float(np.arctan2(sinr_cosp, cosr_cosp))
        sinp = np.clip(2.0 * (q.w * q.y - q.z * q.x), -1.0, 1.0)
        self.latest_pitch_rad = float(np.arcsin(sinp))

    def _on_image(self, msg) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
        if getattr(msg, "encoding", "").lower().startswith("bgr"):
            arr = arr[:, :, ::-1].copy()
        from PIL import Image as PILImage

        resized = PILImage.fromarray(arr).resize((self.cam_cfg.img_w, self.cam_cfg.img_h))
        self.latest_img = np.asarray(resized, dtype=np.float32) / 255.0

    def _on_radar(self, msg) -> None:
        pts = []
        for p in point_cloud2.read_points(msg, field_names=("x", "y", "z", "velocity", "rcs", "snr")):
            pts.append([p[0], p[1], p[2], p[3], p[4], p[5]])
        self.latest_radar = np.asarray(pts, dtype=np.float32) if pts else np.zeros((0, 6), dtype=np.float32)

    @torch.no_grad()
    def _control_loop(self) -> None:
        if self.latest_img is None or self.latest_radar is None:
            return
        img_q = compute_image_quality_cues(self.latest_img)
        stab_pts = stabilize_4d_radar_with_imu(
            self.latest_radar, self.latest_pitch_rad, self.latest_roll_rad, self.cam_cfg.tz
        )
        filt_pts = filter_4d_radar_clutter(stab_pts, self.bev_cfg)
        radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(filt_pts, self.bev_cfg)
        sample_grid, valid_mask = self.cam_cfg.build_bev_projection_grid(
            self.bev_cfg,
            height_anchors=self.height_anchors,
            gait_pitch_rad=self.latest_pitch_rad,
            gait_roll_rad=self.latest_roll_rad,
        )

        out = self.model(
            image=torch.from_numpy(np.transpose(self.latest_img, (2, 0, 1)))[None].to(self.device),
            image_quality=torch.from_numpy(img_q)[None].to(self.device),
            radar_bev=torch.from_numpy(radar_bev)[None].to(self.device),
            radar_pts=torch.from_numpy(radar_pts)[None].to(self.device),
            radar_idx=torch.from_numpy(radar_idx)[None].to(self.device),
            bev_sample_grid=torch.from_numpy(sample_grid)[None].to(self.device),
            bev_valid_mask=torch.from_numpy(valid_mask)[None].to(self.device),
        )
        road_probs = torch.softmax(out["road_logits"][0], dim=0).cpu().numpy()
        q_vis = out["q_vis"][0, 0].cpu().numpy()
        dets = decode_bev_obstacles(out, self.bev_cfg)[0]

        ctrl = plan_local_motion(
            road_probs=road_probs,
            obstacles=dets,
            q_vis_map=q_vis,
            raw_radar_pts=filt_pts,
            bev_cfg=self.bev_cfg,
            intent=self.intent,
            goal_ego_xy=(self.intent.goal_x, self.intent.goal_y),
        )
        if self.intent.robot_type == "quadruped":
            act = self.dog_ctrl.compute(ctrl)
        elif self.intent.robot_type == "mecanum":
            act = self.mecanum_ctrl.compute(ctrl)
        else:
            act = self.car_ctrl.compute(ctrl)

        twist = Twist()
        twist.linear.x = act.linear_x
        twist.linear.y = act.linear_y
        twist.angular.z = act.angular_z
        self.cmd_pub.publish(twist)

        mode_msg = String()
        mode_msg.data = act.gait_mode
        self.mode_pub.publish(mode_msg)
