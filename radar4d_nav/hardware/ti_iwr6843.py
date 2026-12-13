"""TI IWR6843 (60 GHz) 4D mmWave Radar TLV binary parser & Raspberry Pi serial driver.

Supports TI mmWave SDK Out-of-Box Demo binary packets (IWR6843ISK-ODS, IWR6843AOPEVM,
IWR6843ISK) over USB dual UART:
- Enhanced / User CFG port: 115200 bps (e.g. /dev/ttyUSB0)
- Standard / Aux DATA port: 921600 bps (e.g. /dev/ttyUSB1)

CRITICAL COORDINATE CONVENTION:
TI IWR6843 outputs points in the TI radar frame:
    X_ti = Right, Y_ti = Forward (boresight), Z_ti = Up
This module converts them to ISO 8855 / ROS REP-103 vehicle ego frame:
    X_ros = +Y_ti (Forward)
    Y_ros = -X_ti (Left)
    Z_ros = +Z_ti (Up)

Output point cloud format matches ``radar4d_processing.py``:
    ``Nx6 float32`` -> ``[x_ros, y_ros, z_ros, v_r_mps, rcs_proxy_dbsm, snr_db]``
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

TI_MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_STRUCT = struct.Struct("<8s8I")  # 8B magic + 8 * uint32 = 40 bytes
TLV_HEADER_STRUCT = struct.Struct("<II")  # type (uint32), length (uint32)
POINT_STRUCT = struct.Struct("<ffff")  # x_ti, y_ti, z_ti, doppler_mps (16 bytes)
SIDE_INFO_STRUCT = struct.Struct("<HH")  # snr_0p1db, noise_0p1db (4 bytes)

TLV_TYPE_DETECTED_POINTS = 1
TLV_TYPE_SIDE_INFO = 7


@dataclass
class IWR6843Frame:
    """Decoded 4D mmWave radar frame from TI IWR6843."""

    frame_number: int
    num_detected_obj: int
    points_ros: np.ndarray  # (N, 6) [x, y, z, v_r, rcs_proxy, snr_db]
    raw_points_ti: np.ndarray  # (N, 4) [x_ti, y_ti, z_ti, doppler]
    noise_db: np.ndarray  # (N,) noise floor in dB
    timestamp_s: float = 0.0


def ti_to_ros_coords(points_ti_xyz: np.ndarray) -> np.ndarray:
    """Convert TI radar coordinates (X right, Y forward, Z up) to ISO/ROS (X forward, Y left, Z up)."""
    pts = np.asarray(points_ti_xyz, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 1]  # X_ros = +Y_ti (forward)
    out[:, 1] = -pts[:, 0]  # Y_ros = -X_ti (left)
    out[:, 2] = pts[:, 2]  # Z_ros = +Z_ti (up)
    return out


def estimate_rcs_proxy_dbsm(
    points_xyz: np.ndarray,
    snr_db: np.ndarray,
    ref_offset_db: float = -18.0,
) -> np.ndarray:
    """Compute a range-compensated RCS proxy (dBsm) from SNR and slant range.

    By the radar range equation, received SNR scales roughly as RCS / R^4,
    so ``RCS_dBsm ~= SNR_dB + 40 * log10(max(R, 0.5)) + ref_offset_db``.
    """
    if points_xyz.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    r = np.linalg.norm(points_xyz, axis=1).clip(0.5, 100.0)
    rcs = snr_db + 40.0 * np.log10(r) + ref_offset_db
    return np.clip(rcs, -20.0, 45.0).astype(np.float32)


def parse_iwr6843_tlv_frame(
    raw_bytes: bytes,
    timestamp_s: float | None = None,
) -> IWR6843Frame:
    """Parse a single TI mmWave SDK binary packet into an ``IWR6843Frame``."""
    if len(raw_bytes) < HEADER_STRUCT.size:
        raise ValueError(f"Packet too short for IWR6843 header: {len(raw_bytes)} bytes")

    (
        magic,
        _version,
        total_packet_len,
        _platform,
        frame_number,
        _time_cpu_cycles,
        num_detected_obj,
        num_tlvs,
        _subframe_num,
    ) = HEADER_STRUCT.unpack_from(raw_bytes, 0)

    if magic != TI_MAGIC_WORD:
        raise ValueError("Invalid TI IWR6843 magic word")
    if total_packet_len < HEADER_STRUCT.size or total_packet_len > 65536:
        raise ValueError(f"Invalid TI IWR6843 packet length in header: {total_packet_len}B")
    if len(raw_bytes) < total_packet_len:
        raise ValueError(
            f"Incomplete TI IWR6843 packet: got {len(raw_bytes)}B, header expects {total_packet_len}B"
        )

    offset = HEADER_STRUCT.size
    raw_points_ti = np.zeros((0, 4), dtype=np.float32)
    snr_db: np.ndarray | None = None
    noise_db: np.ndarray | None = None

    for _ in range(num_tlvs):
        if offset + TLV_HEADER_STRUCT.size > total_packet_len:
            break
        tlv_type, tlv_len = TLV_HEADER_STRUCT.unpack_from(raw_bytes, offset)
        offset += TLV_HEADER_STRUCT.size
        payload_end = offset + tlv_len
        if payload_end > total_packet_len:
            break

        if tlv_type == TLV_TYPE_DETECTED_POINTS:
            n_pts = tlv_len // POINT_STRUCT.size
            if n_pts > 0:
                pts = np.frombuffer(
                    raw_bytes,
                    dtype=np.dtype("<f4"),
                    count=n_pts * 4,
                    offset=offset,
                ).reshape(n_pts, 4)
                raw_points_ti = pts.astype(np.float32, copy=True)
        elif tlv_type == TLV_TYPE_SIDE_INFO:
            n_side = tlv_len // SIDE_INFO_STRUCT.size
            if n_side > 0:
                side = np.frombuffer(
                    raw_bytes,
                    dtype=np.dtype("<u2"),
                    count=n_side * 2,
                    offset=offset,
                ).reshape(n_side, 2)
                # TI mmWave SDK stores SNR and Noise in 0.1 dB increments
                snr_db = (side[:, 0].astype(np.float32)) * 0.1
                noise_db = (side[:, 1].astype(np.float32)) * 0.1

        offset = payload_end

    n = raw_points_ti.shape[0]
    if n == 0:
        points_ros = np.zeros((0, 6), dtype=np.float32)
        noise_arr = np.zeros((0,), dtype=np.float32)
    else:
        if snr_db is None or snr_db.shape[0] != n:
            snr_arr = np.full((n,), 15.0, dtype=np.float32)
        else:
            snr_arr = snr_db
        if noise_db is None or noise_db.shape[0] != n:
            noise_arr = np.full((n,), 40.0, dtype=np.float32)
        else:
            noise_arr = noise_db

        # Drop any points corrupted by UART bit flips (NaN/Inf or unphysical coordinates)
        finite_mask = np.isfinite(raw_points_ti).all(axis=1) & np.isfinite(snr_arr) & np.isfinite(noise_arr)
        if not np.all(finite_mask):
            raw_points_ti = raw_points_ti[finite_mask]
            snr_arr = snr_arr[finite_mask]
            noise_arr = noise_arr[finite_mask]

        if raw_points_ti.shape[0] == 0:
            points_ros = np.zeros((0, 6), dtype=np.float32)
        else:
            xyz_ros = ti_to_ros_coords(raw_points_ti[:, :3])
            doppler = raw_points_ti[:, 3]
            rcs_proxy = estimate_rcs_proxy_dbsm(xyz_ros, snr_arr)
            points_ros = np.column_stack([xyz_ros, doppler, rcs_proxy, snr_arr]).astype(np.float32)

    return IWR6843Frame(
        frame_number=int(frame_number),
        num_detected_obj=int(num_detected_obj),
        points_ros=points_ros,
        raw_points_ti=raw_points_ti,
        noise_db=noise_arr,
        timestamp_s=time.time() if timestamp_s is None else float(timestamp_s),
    )


def pack_iwr6843_tlv_frame(
    points_ti: np.ndarray,
    snr_db: np.ndarray | None = None,
    noise_db: np.ndarray | None = None,
    frame_number: int = 1,
    version: int = 0x03060000,
    platform: int = 0x000A6843,
) -> bytes:
    """Pack points into a valid TI IWR6843 mmWave SDK binary packet (for tests & replay)."""
    pts = np.asarray(points_ti, dtype="<f4").reshape(-1, 4)
    n = pts.shape[0]

    tlv_chunks: list[bytes] = []
    if n > 0:
        pts_payload = pts.tobytes()
        tlv_chunks.append(TLV_HEADER_STRUCT.pack(TLV_TYPE_DETECTED_POINTS, len(pts_payload)) + pts_payload)

        if snr_db is not None or noise_db is not None:
            snr_arr = np.full((n,), 15.0, dtype=np.float32) if snr_db is None else np.asarray(snr_db, dtype=np.float32)
            noi_arr = np.full((n,), 40.0, dtype=np.float32) if noise_db is None else np.asarray(noise_db, dtype=np.float32)
            side = np.column_stack([np.round(snr_arr * 10.0), np.round(noi_arr * 10.0)]).clip(0, 65535).astype("<u2")
            side_payload = side.tobytes()
            tlv_chunks.append(TLV_HEADER_STRUCT.pack(TLV_TYPE_SIDE_INFO, len(side_payload)) + side_payload)

    body = b"".join(tlv_chunks)
    raw_len = HEADER_STRUCT.size + len(body)
    # TI packets are 32-byte aligned
    pad_len = (-raw_len) % 32
    total_len = raw_len + pad_len

    header = HEADER_STRUCT.pack(
        TI_MAGIC_WORD,
        version,
        total_len,
        platform,
        frame_number,
        0,
        n,
        len(tlv_chunks),
        0,
    )
    return header + body + (b"\x00" * pad_len)


class TIIWR6843SerialReader:
    """Direct Raspberry Pi dual-UART reader for TI IWR6843 (optional ``pyserial``)."""

    def __init__(
        self,
        cfg_port: str = "/dev/ttyUSB0",
        data_port: str = "/dev/ttyUSB1",
        cfg_baud: int = 115200,
        data_baud: int = 921600,
        timeout: float = 0.05,
    ) -> None:
        self.cfg_port = cfg_port
        self.data_port = data_port
        self.cfg_baud = cfg_baud
        self.data_baud = data_baud
        self.timeout = timeout
        self._cfg_ser = None
        self._data_ser = None
        self._buf = bytearray()

    def __enter__(self) -> "TIIWR6843SerialReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install pyserial on Raspberry Pi: pip install pyserial") from exc

        self._cfg_ser = serial.Serial(self.cfg_port, self.cfg_baud, timeout=self.timeout)
        self._data_ser = serial.Serial(self.data_port, self.data_baud, timeout=self.timeout)
        self._buf.clear()

    def send_cfg_file(self, cfg_path: str | Path, line_delay_s: float = 0.03) -> list[str]:
        """Stream a TI mmWave Visualizer `.cfg` chirp profile to the radar CFG UART."""
        if self._cfg_ser is None:
            raise RuntimeError("Call open() before send_cfg_file()")
        cfg_file = Path(cfg_path)
        if not cfg_file.exists():
            raise FileNotFoundError(f"TI IWR6843 config file not found: {cfg_file}")
        responses: list[str] = []
        for raw_line in cfg_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            self._cfg_ser.write((line + "\n").encode("ascii"))
            time.sleep(line_delay_s)
            resp = self._cfg_ser.read(self._cfg_ser.in_waiting or 64).decode("ascii", errors="ignore").strip()
            responses.append(resp)
            if "error" in resp.lower():
                raise RuntimeError(f"TI IWR6843 rejected config line '{line}': {resp}")
        return responses

    def feed_bytes(self, chunk: bytes) -> list[IWR6843Frame]:
        """Append raw UART bytes into the ring buffer and extract all complete frames."""
        self._buf.extend(chunk)
        frames: list[IWR6843Frame] = []

        while True:
            idx = self._buf.find(TI_MAGIC_WORD)
            if idx < 0:
                # Keep last 7 bytes in case magic word splits across reads
                if len(self._buf) > len(TI_MAGIC_WORD) - 1:
                    del self._buf[: -(len(TI_MAGIC_WORD) - 1)]
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < HEADER_STRUCT.size:
                break

            total_len = struct.unpack_from("<I", self._buf, 12)[0]
            if total_len < HEADER_STRUCT.size or total_len > 65536:
                # Corrupted header length; skip magic word and resync
                del self._buf[: len(TI_MAGIC_WORD)]
                continue
            if len(self._buf) < total_len:
                break

            pkt = bytes(self._buf[:total_len])
            del self._buf[:total_len]
            try:
                frames.append(parse_iwr6843_tlv_frame(pkt))
            except ValueError:
                continue

        return frames

    def read_frames(self, stop_event=None) -> Iterator[IWR6843Frame]:
        if self._data_ser is None:
            raise RuntimeError("Call open() before read_frames()")
        while stop_event is None or not stop_event.is_set():
            n_wait = int(self._data_ser.in_waiting)
            chunk = self._data_ser.read(max(n_wait, 512))
            if chunk:
                for frame in self.feed_bytes(chunk):
                    yield frame

    def close(self) -> None:
        if self._cfg_ser is not None:
            try:
                self._cfg_ser.close()
            finally:
                self._cfg_ser = None
        if self._data_ser is not None:
            try:
                self._data_ser.close()
            finally:
                self._data_ser = None
