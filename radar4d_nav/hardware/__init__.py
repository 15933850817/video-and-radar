"""Hardware drivers & protocols for the physical UGV stack:
- Raspberry Pi 4B/5 high-level compute
- TI IWR6843 60 GHz 4D mmWave Radar (dual UART TLV parser)
- DJI RoboMaster Development Board Type A (DB8548) Mecanum chassis UART protocol
"""

from .robomaster_a_protocol import (
    DRIVE_MODE_TO_ID,
    ID_TO_DRIVE_MODE,
    ChassisCommandPacket,
    ChassisFeedbackPacket,
    RoboMasterTypeASerialBridge,
    cmd_packet_from_actuation,
    crc16_ccitt,
    decode_chassis_cmd,
    decode_chassis_feedback,
    encode_chassis_cmd,
    encode_chassis_feedback,
)
from .ti_iwr6843 import (
    TI_MAGIC_WORD,
    IWR6843Frame,
    TIIWR6843SerialReader,
    estimate_rcs_proxy_dbsm,
    pack_iwr6843_tlv_frame,
    parse_iwr6843_tlv_frame,
    ti_to_ros_coords,
)

__all__ = [
    "TI_MAGIC_WORD",
    "IWR6843Frame",
    "TIIWR6843SerialReader",
    "ti_to_ros_coords",
    "estimate_rcs_proxy_dbsm",
    "parse_iwr6843_tlv_frame",
    "pack_iwr6843_tlv_frame",
    "DRIVE_MODE_TO_ID",
    "ID_TO_DRIVE_MODE",
    "ChassisCommandPacket",
    "ChassisFeedbackPacket",
    "RoboMasterTypeASerialBridge",
    "cmd_packet_from_actuation",
    "crc16_ccitt",
    "encode_chassis_cmd",
    "decode_chassis_cmd",
    "encode_chassis_feedback",
    "decode_chassis_feedback",
]
