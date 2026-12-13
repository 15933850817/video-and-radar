"""Binary UART protocol between Raspberry Pi and DJI RoboMaster Development Board Type A (DB8548).

Hardware Architecture:
- High-level compute: Raspberry Pi 4B / 5 (runs QAG-Fusion++ CPU/ONNX + planner + LLM client)
- Low-level controller: DJI RoboMaster Type A (STM32F427IIH6, onboard MPU6500 IMU + IST8310,
  2x CAN bus for 4x M3508/C620 Mecanum wheel ESCs, DBUS for DR16 RC hardware E-stop)

Wire Format (Little-Endian, matches ``firmware/robomaster_type_a/rm_a_uart_bridge.h``):
1. Command Frame (Pi -> RoboMaster A-Board, 50 Hz, 19 bytes total):
   [0..1]   Header: 0xAA 0x55
   [2]      MsgType: 0x01
   [3..16]  Payload (<fffBB): vx (m/s), vy (m/s), wz (rad/s), drive_mode_id (u8), e_stop (u8)
   [17..18] CRC16-CCITT (<H) over bytes [0..16]

2. Feedback Frame (RoboMaster A-Board -> Pi, 100-200 Hz, 30 bytes total):
   [0..1]   Header: 0xAA 0x55
   [2]      MsgType: 0x02
   [3..27]  Payload (<ffffffB): pitch_rad, roll_rad, yaw_rad, odom_vx, odom_vy, odom_wz, rc_override_flag
   [28..29] CRC16-CCITT (<H) over bytes [0..27]
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from ..planning.controller import RobotActuationCommand

FRAME_HEADER = b"\xaa\x55"
MSG_TYPE_CHASSIS_CMD = 0x01
MSG_TYPE_CHASSIS_FEEDBACK = 0x02

CMD_PAYLOAD_STRUCT = struct.Struct("<fffBB")  # 14 bytes
FB_PAYLOAD_STRUCT = struct.Struct("<ffffffB")  # 25 bytes
CRC_STRUCT = struct.Struct("<H")  # 2 bytes

CMD_FRAME_SIZE = 2 + 1 + CMD_PAYLOAD_STRUCT.size + 2  # 19 bytes
FB_FRAME_SIZE = 2 + 1 + FB_PAYLOAD_STRUCT.size + 2  # 30 bytes

DRIVE_MODE_TO_ID: dict[str, int] = {
    "EMERGENCY_BRAKE": 0,
    "MECANUM_OMNI_NORMAL": 1,
    "MECANUM_CAUTIOUS": 2,
    "MECANUM_SLIP_SAFE": 3,
    "MECANUM_WET_ANTI_SKID": 4,
    "MECANUM_GRAVEL_TRACTION": 5,
    "MECANUM_POTHOLE_CREEP": 6,
    # Compatibility aliases for differential car modes
    "DRIVE_NORMAL": 1,
    "DRIVE_CAUTIOUS": 2,
    "SLIP_SAFE_CAUTIOUS": 3,
    "WET_ANTI_SKID": 4,
    "GRAVEL_TRACTION_CTRL": 5,
    "POTHOLE_CREEP": 6,
}

ID_TO_DRIVE_MODE: dict[int, str] = {
    0: "EMERGENCY_BRAKE",
    1: "MECANUM_OMNI_NORMAL",
    2: "MECANUM_CAUTIOUS",
    3: "MECANUM_SLIP_SAFE",
    4: "MECANUM_WET_ANTI_SKID",
    5: "MECANUM_GRAVEL_TRACTION",
    6: "MECANUM_POTHOLE_CREEP",
}


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """CRC16-CCITT (poly 0x1021, init 0xFFFF) matching STM32 C firmware byte-for-byte."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass
class ChassisCommandPacket:
    """Pi -> RoboMaster Type A Mecanum chassis velocity & safety command."""

    vx: float
    vy: float
    wz: float
    drive_mode_id: int = 1
    e_stop: bool = False


@dataclass
class ChassisFeedbackPacket:
    """RoboMaster Type A -> Pi IMU attitude (MPU6500) + M3508 wheel odometry + RC override state."""

    pitch_rad: float
    roll_rad: float
    yaw_rad: float
    odom_vx: float
    odom_vy: float
    odom_wz: float
    rc_override_flag: bool = False


def cmd_packet_from_actuation(act: RobotActuationCommand) -> ChassisCommandPacket:
    """Convert a ``RobotActuationCommand`` into a wire-ready ``ChassisCommandPacket``."""
    mode_id = DRIVE_MODE_TO_ID.get(act.gait_mode, 2)
    return ChassisCommandPacket(
        vx=0.0 if act.emergency_brake else float(act.linear_x),
        vy=0.0 if act.emergency_brake else float(act.linear_y),
        wz=0.0 if act.emergency_brake else float(act.angular_z),
        drive_mode_id=0 if act.emergency_brake else mode_id,
        e_stop=bool(act.emergency_brake),
    )


def _ensure_finite(name: str, *values: float) -> None:
    for v in values:
        if not (v == v and abs(v) != float("inf")):
            raise ValueError(f"Non-finite float in {name}: {v}")


def encode_chassis_cmd(pkt: ChassisCommandPacket) -> bytes:
    """Serialize ``ChassisCommandPacket`` into a 19-byte CRC16-protected binary frame."""
    _ensure_finite("ChassisCommandPacket", float(pkt.vx), float(pkt.vy), float(pkt.wz))
    body = (
        FRAME_HEADER
        + bytes([MSG_TYPE_CHASSIS_CMD])
        + CMD_PAYLOAD_STRUCT.pack(
            float(pkt.vx),
            float(pkt.vy),
            float(pkt.wz),
            int(pkt.drive_mode_id) & 0xFF,
            1 if pkt.e_stop else 0,
        )
    )
    crc = crc16_ccitt(body)
    return body + CRC_STRUCT.pack(crc)


def decode_chassis_cmd(frame: bytes) -> ChassisCommandPacket:
    """Validate and decode a 19-byte ``ChassisCommandPacket`` frame."""
    if len(frame) != CMD_FRAME_SIZE:
        raise ValueError(f"Expected {CMD_FRAME_SIZE}B cmd frame, got {len(frame)}B")
    if frame[:2] != FRAME_HEADER or frame[2] != MSG_TYPE_CHASSIS_CMD:
        raise ValueError("Invalid RoboMaster cmd frame header or message type")
    expected_crc = crc16_ccitt(frame[:-2])
    actual_crc = CRC_STRUCT.unpack_from(frame, CMD_FRAME_SIZE - 2)[0]
    if actual_crc != expected_crc:
        raise ValueError(f"CRC16 mismatch: expected 0x{expected_crc:04X}, got 0x{actual_crc:04X}")
    vx, vy, wz, mode_id, e_stop = CMD_PAYLOAD_STRUCT.unpack_from(frame, 3)
    _ensure_finite("decoded ChassisCommandPacket", float(vx), float(vy), float(wz))
    return ChassisCommandPacket(
        vx=float(vx),
        vy=float(vy),
        wz=float(wz),
        drive_mode_id=int(mode_id),
        e_stop=bool(e_stop),
    )


def encode_chassis_feedback(pkt: ChassisFeedbackPacket) -> bytes:
    """Serialize ``ChassisFeedbackPacket`` into a 30-byte CRC16-protected binary frame."""
    _ensure_finite(
        "ChassisFeedbackPacket",
        float(pkt.pitch_rad),
        float(pkt.roll_rad),
        float(pkt.yaw_rad),
        float(pkt.odom_vx),
        float(pkt.odom_vy),
        float(pkt.odom_wz),
    )
    body = (
        FRAME_HEADER
        + bytes([MSG_TYPE_CHASSIS_FEEDBACK])
        + FB_PAYLOAD_STRUCT.pack(
            float(pkt.pitch_rad),
            float(pkt.roll_rad),
            float(pkt.yaw_rad),
            float(pkt.odom_vx),
            float(pkt.odom_vy),
            float(pkt.odom_wz),
            1 if pkt.rc_override_flag else 0,
        )
    )
    crc = crc16_ccitt(body)
    return body + CRC_STRUCT.pack(crc)


def decode_chassis_feedback(frame: bytes) -> ChassisFeedbackPacket:
    """Validate and decode a 30-byte ``ChassisFeedbackPacket`` frame."""
    if len(frame) != FB_FRAME_SIZE:
        raise ValueError(f"Expected {FB_FRAME_SIZE}B feedback frame, got {len(frame)}B")
    if frame[:2] != FRAME_HEADER or frame[2] != MSG_TYPE_CHASSIS_FEEDBACK:
        raise ValueError("Invalid RoboMaster feedback frame header or message type")
    expected_crc = crc16_ccitt(frame[:-2])
    actual_crc = CRC_STRUCT.unpack_from(frame, FB_FRAME_SIZE - 2)[0]
    if actual_crc != expected_crc:
        raise ValueError(f"CRC16 mismatch: expected 0x{expected_crc:04X}, got 0x{actual_crc:04X}")
    pitch, roll, yaw, ovx, ovy, owz, rc_ovr = FB_PAYLOAD_STRUCT.unpack_from(frame, 3)
    _ensure_finite(
        "decoded ChassisFeedbackPacket",
        float(pitch),
        float(roll),
        float(yaw),
        float(ovx),
        float(ovy),
        float(owz),
    )
    return ChassisFeedbackPacket(
        pitch_rad=float(pitch),
        roll_rad=float(roll),
        yaw_rad=float(yaw),
        odom_vx=float(ovx),
        odom_vy=float(ovy),
        odom_wz=float(owz),
        rc_override_flag=bool(rc_ovr),
    )


class RoboMasterTypeASerialBridge:
    """Raspberry Pi UART bridge to DJI RoboMaster Type A board (optional ``pyserial``)."""

    def __init__(self, port: str = "/dev/ttyAMA0", baudrate: int = 115200, timeout: float = 0.02) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser = None
        self._rx_buf = bytearray()

    def __enter__(self) -> "RoboMasterTypeASerialBridge":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install pyserial on Raspberry Pi: pip install pyserial") from exc
        self._ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        self._rx_buf.clear()

    def send_command(self, pkt: ChassisCommandPacket) -> int:
        if self._ser is None:
            raise RuntimeError("Call open() before send_command()")
        raw = encode_chassis_cmd(pkt)
        return int(self._ser.write(raw))

    def send_estop(self) -> int:
        """Immediately transmit a zero-velocity E-STOP command frame."""
        return self.send_command(ChassisCommandPacket(0.0, 0.0, 0.0, drive_mode_id=0, e_stop=True))

    def send_actuation(self, act: RobotActuationCommand) -> int:
        return self.send_command(cmd_packet_from_actuation(act))

    def feed_feedback_bytes(self, chunk: bytes) -> list[ChassisFeedbackPacket]:
        """Parse streaming RX bytes and return all valid feedback packets."""
        self._rx_buf.extend(chunk)
        packets: list[ChassisFeedbackPacket] = []
        while True:
            idx = self._rx_buf.find(FRAME_HEADER)
            if idx < 0:
                if len(self._rx_buf) > 1:
                    del self._rx_buf[:-1]
                break
            if idx > 0:
                del self._rx_buf[:idx]
            if len(self._rx_buf) < FB_FRAME_SIZE:
                break
            if self._rx_buf[2] != MSG_TYPE_CHASSIS_FEEDBACK:
                del self._rx_buf[:2]
                continue
            candidate = bytes(self._rx_buf[:FB_FRAME_SIZE])
            try:
                packets.append(decode_chassis_feedback(candidate))
                del self._rx_buf[:FB_FRAME_SIZE]
            except ValueError:
                del self._rx_buf[:2]
        return packets

    def poll_feedback(self, non_blocking: bool = True) -> list[ChassisFeedbackPacket]:
        if self._ser is None:
            raise RuntimeError("Call open() before poll_feedback()")
        n_wait = int(self._ser.in_waiting)
        if non_blocking and n_wait == 0:
            return []
        chunk = self._ser.read(n_wait if non_blocking else max(n_wait, FB_FRAME_SIZE))
        return self.feed_feedback_bytes(chunk) if chunk else []

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None
