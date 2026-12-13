"""Unified Robot Motion Controllers for Differential Wheeled Car and Quadruped Robot."""

from __future__ import annotations

from dataclasses import dataclass

from radar4d_nav.planning.planner import ControlOutput


@dataclass
class RobotActuationCommand:
    """Platform-specific actuation command ready for hardware driver, RoboMaster UART, or ROS 2 `/cmd_vel`."""

    robot_type: str  # 'car', 'mecanum', or 'quadruped'
    linear_x: float
    linear_y: float
    angular_z: float
    gait_mode: str  # driving mode or quadruped gait name
    wheel_left_vel: float = 0.0
    wheel_right_vel: float = 0.0
    wheel_fl_radps: float = 0.0
    wheel_fr_radps: float = 0.0
    wheel_rl_radps: float = 0.0
    wheel_rr_radps: float = 0.0
    emergency_brake: bool = False


class DifferentialCarController:
    """Converts (v, omega) into differential-drive wheel speeds & Twist `/cmd_vel`."""

    def __init__(self, track_width: float = 0.42, max_wheel_speed: float = 1.6) -> None:
        self.track_width = track_width
        self.max_wheel_speed = max_wheel_speed

    def compute(self, ctrl: ControlOutput) -> RobotActuationCommand:
        if ctrl.emergency_brake:
            return RobotActuationCommand(
                robot_type="car",
                linear_x=0.0,
                linear_y=0.0,
                angular_z=float(ctrl.omega * 0.4),
                gait_mode="EMERGENCY_BRAKE",
                wheel_left_vel=0.0,
                wheel_right_vel=0.0,
                emergency_brake=True,
            )

        v = float(ctrl.v) if ctrl.v == ctrl.v else 0.0
        om = float(ctrl.omega) if ctrl.omega == ctrl.omega else 0.0
        if ctrl.ahead_road_class == 4:  # obstacle directly ahead -> cautious slow crawl
            drive_mode = "DRIVE_CAUTIOUS"
            v = min(v, 0.35)
            om *= 0.85
        elif ctrl.ahead_road_class == 1:  # wet_water: anti-skid speed & steering damping
            drive_mode = "WET_ANTI_SKID"
            v *= 0.68
            om *= 0.78
        elif ctrl.ahead_road_class == 2:  # gravel_rough: traction-limited crawl
            drive_mode = "GRAVEL_TRACTION_CTRL"
            v *= 0.78
            om *= 0.85
        elif ctrl.ahead_road_class == 3:  # pothole_curb: chassis-protection slow crawl
            drive_mode = "POTHOLE_CREEP"
            v *= 0.55
            om *= 0.80
        elif ctrl.uncertainty_safety_override:
            # Vision degraded -> 60/77GHz radar blind to specular puddles -> override aggressive NL speed & yaw
            drive_mode = "SLIP_SAFE_CAUTIOUS"
            v = min(v, 0.65)
            om *= 0.82
        elif v < 0.75:
            drive_mode = "DRIVE_CAUTIOUS"
        else:
            drive_mode = "DRIVE_NORMAL"

        v_l = max(-self.max_wheel_speed, min(self.max_wheel_speed, v - 0.5 * om * self.track_width))
        v_r = max(-self.max_wheel_speed, min(self.max_wheel_speed, v + 0.5 * om * self.track_width))
        return RobotActuationCommand(
            robot_type="car",
            linear_x=float(v),
            linear_y=0.0,
            angular_z=float(om),
            gait_mode=drive_mode,
            wheel_left_vel=float(v_l),
            wheel_right_vel=float(v_r),
            emergency_brake=False,
        )


class QuadrupedController:
    """Converts (v, omega) + fused road surface class into quadruped body Twist & adaptive gait."""

    def compute(self, ctrl: ControlOutput) -> RobotActuationCommand:
        if ctrl.emergency_brake:
            return RobotActuationCommand(
                robot_type="quadruped",
                linear_x=0.0,
                linear_y=0.0,
                angular_z=float(ctrl.omega * 0.5),
                gait_mode="STAND_EMERGENCY_STOP",
                emergency_brake=True,
            )

        v = float(ctrl.v) if ctrl.v == ctrl.v else 0.0
        om = float(ctrl.omega) if ctrl.omega == ctrl.omega else 0.0
        if ctrl.ahead_road_class == 4:  # obstacle directly ahead
            gait = "TROT_CAUTIOUS"
            v = min(v, 0.35)
        elif ctrl.ahead_road_class == 1:  # wet_water
            gait = "SLIP_GUARD_WALK"
            v *= 0.70
        elif ctrl.ahead_road_class == 2:  # gravel_rough
            gait = "HIGH_STEP_ROUGH"
            v *= 0.80
        elif ctrl.ahead_road_class == 3:  # pothole_curb
            gait = "HIGH_STEP_CLIMB"
            v *= 0.60
        elif ctrl.uncertainty_safety_override:
            # Vision degraded -> radar cannot observe wet puddles -> enforce slip-guard cautious gait
            gait = "SLIP_GUARD_CAUTIOUS"
            v = min(v, 0.65)
        elif v < 0.70:
            gait = "TROT_CAUTIOUS"
        else:
            gait = "TROT_NORMAL"

        return RobotActuationCommand(
            robot_type="quadruped",
            linear_x=float(v),
            linear_y=0.0,
            angular_z=float(om),
            gait_mode=gait,
            emergency_brake=False,
        )


class MecanumCarController:
    """3-DoF Omni-Directional Mecanum UGV Controller for DJI RoboMaster Type A (DB8548) + 4x M3508.

    Standard X-configuration Mecanum inverse kinematics (ISO: +X fwd, +Y left, +Z CCW):
      w_fl = (vx - vy - (Lx + Ly) * wz) / r
      w_fr = (vx + vy + (Lx + Ly) * wz) / r
      w_rl = (vx + vy - (Lx + Ly) * wz) / r
      w_rr = (vx - vy + (Lx + Ly) * wz) / r

    Because Mecanum rollers are especially prone to lateral skidding on wet puddles and loose gravel,
    this controller aggressively damps vy and wz whenever wet/gravel or modality-uncertainty override triggers.
    """

    def __init__(
        self,
        wheel_radius: float = 0.076,   # Standard 152mm RoboMaster Mecanum wheel radius (m)
        half_wheelbase_x: float = 0.20,  # Matches firmware RM_HALF_WHEELBASE_X_M
        half_track_y: float = 0.20,      # Matches firmware RM_HALF_TRACK_Y_M
        max_wheel_radps: float = 20.0,
        max_lateral_speed: float = 0.60,
        max_yaw_rate: float = 1.50,
    ) -> None:
        self.r = wheel_radius
        self.k_geom = half_wheelbase_x + half_track_y
        self.max_wheel_radps = max_wheel_radps
        self.max_lateral_speed = max_lateral_speed
        self.max_yaw_rate = max_yaw_rate

    def inverse_kinematics(self, vx: float, vy: float, wz: float) -> tuple[float, float, float, float]:
        if not all(val == val and abs(val) != float("inf") for val in (vx, vy, wz)):
            return 0.0, 0.0, 0.0, 0.0
        w_fl = (vx - vy - self.k_geom * wz) / self.r
        w_fr = (vx + vy + self.k_geom * wz) / self.r
        w_rl = (vx + vy - self.k_geom * wz) / self.r
        w_rr = (vx - vy + self.k_geom * wz) / self.r
        peak = max(abs(w_fl), abs(w_fr), abs(w_rl), abs(w_rr), self.max_wheel_radps)
        scale = self.max_wheel_radps / peak
        return w_fl * scale, w_fr * scale, w_rl * scale, w_rr * scale

    def compute(self, ctrl: ControlOutput, desired_vy: float = 0.0) -> RobotActuationCommand:
        if ctrl.emergency_brake or not all(
            val == val and abs(val) != float("inf") for val in (ctrl.v, ctrl.omega, desired_vy)
        ):
            return RobotActuationCommand(
                robot_type="mecanum",
                linear_x=0.0,
                linear_y=0.0,
                angular_z=0.0,
                gait_mode="EMERGENCY_BRAKE",
                emergency_brake=True,
            )

        vx = float(ctrl.v)
        vy = float(max(-self.max_lateral_speed, min(self.max_lateral_speed, desired_vy)))
        wz = float(max(-self.max_yaw_rate, min(self.max_yaw_rate, ctrl.omega)))

        # Allow gentle lateral strafing from lookahead path ONLY when moving forward (not rotating in place)
        if abs(vy) < 1e-4 and vx > 0.05 and len(ctrl.path_world) > 1:
            look_y = ctrl.path_world[min(3, len(ctrl.path_world) - 1)][1]
            vy = float(max(-0.35, min(0.35, look_y * 0.25)))

        if ctrl.ahead_road_class == 4:  # obstacle directly ahead -> cautious slow creep, suppress strafe
            mode = "MECANUM_CAUTIOUS"
            vx = min(vx, 0.35)
            vy *= 0.20
            wz *= 0.80
        elif ctrl.ahead_road_class == 1:  # wet_water: Mecanum rollers skid easily -> cut vy sharply
            mode = "MECANUM_WET_ANTI_SKID"
            vx *= 0.65
            vy *= 0.25
            wz *= 0.70
        elif ctrl.ahead_road_class == 2:  # gravel_rough
            mode = "MECANUM_GRAVEL_TRACTION"
            vx *= 0.75
            vy *= 0.35
            wz *= 0.80
        elif ctrl.ahead_road_class == 3:  # pothole_curb
            mode = "MECANUM_POTHOLE_CREEP"
            vx *= 0.50
            vy *= 0.30
            wz *= 0.75
        elif ctrl.uncertainty_safety_override:
            # Vision degraded -> radar blind to wet puddles -> suppress aggressive speed & lateral strafe
            mode = "MECANUM_SLIP_SAFE"
            vx = min(vx, 0.65)
            vy *= 0.30
            wz *= 0.78
        elif vx < 0.75:
            mode = "MECANUM_CAUTIOUS"
        else:
            mode = "MECANUM_OMNI_NORMAL"

        w_fl, w_fr, w_rl, w_rr = self.inverse_kinematics(vx, vy, wz)
        return RobotActuationCommand(
            robot_type="mecanum",
            linear_x=float(vx),
            linear_y=float(vy),
            angular_z=float(wz),
            gait_mode=mode,
            wheel_fl_radps=float(w_fl),
            wheel_fr_radps=float(w_fr),
            wheel_rl_radps=float(w_rl),
            wheel_rr_radps=float(w_rr),
            emergency_brake=False,
        )
