/**
 * @file rm_a_uart_bridge.h
 * @brief STM32F427IIH6 (DJI RoboMaster Development Board Type A / DB8548)
 *        UART Binary Protocol, Mecanum Inverse Kinematics & Hardware Safety Arbitration
 *
 * Matches Python host driver: radar4d_nav/hardware/robomaster_a_protocol.py
 *
 * Key Safety Rules (Highest -> Lowest Priority):
 *   1. DR16 RC Switch = DOWN (or RC lost) -> Hardware E-STOP (all M3508 currents = 0)
 *   2. DR16 RC Switch = MID               -> Manual RC override (ignores Raspberry Pi)
 *   3. DR16 RC Switch = UP                -> Autonomous Raspberry Pi control, subject to:
 *        - Valid CRC16-CCITT frame
 *        - e_stop == 0
 *        - Watchdog timeout: > 300 ms without valid Pi command -> automatic zero velocity brake
 */

#ifndef RM_A_UART_BRIDGE_H
#define RM_A_UART_BRIDGE_H

#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RM_FRAME_HEAD0            0xAAU
#define RM_FRAME_HEAD1            0x55U
#define RM_MSG_TYPE_CMD           0x01U
#define RM_MSG_TYPE_FEEDBACK      0x02U

#define RM_UART_WATCHDOG_MS       300U

/* Default DJI M3508 + 152mm Mecanum wheel parameters (adjust to actual chassis measurements) */
#define RM_WHEEL_RADIUS_M         0.076f     /* 152 mm diameter Mecanum wheel */
#define RM_HALF_WHEELBASE_X_M     0.200f     /* L_x: half front-rear axle distance */
#define RM_HALF_TRACK_Y_M         0.200f     /* L_y: half left-right wheel track */
#define RM_M3508_GEAR_RATIO       (3591.0f / 187.0f) /* ~19.2032:1 planetary gearbox */
#define RM_MAX_MOTOR_RPM          7500.0f    /* Safe M3508 rotor RPM cap */

typedef enum {
    RM_MODE_EMERGENCY_BRAKE       = 0,
    RM_MODE_MECANUM_OMNI_NORMAL   = 1,
    RM_MODE_MECANUM_CAUTIOUS      = 2,
    RM_MODE_MECANUM_SLIP_SAFE     = 3,
    RM_MODE_MECANUM_WET_ANTI_SKID = 4,
    RM_MODE_MECANUM_GRAVEL        = 5,
    RM_MODE_MECANUM_POTHOLE_CREEP = 6
} RM_DriveMode_t;

/** Pi -> RoboMaster Type A (19 bytes, Little-Endian) */
typedef struct __attribute__((packed)) {
    uint8_t  head0;          /* 0xAA */
    uint8_t  head1;          /* 0x55 */
    uint8_t  msg_type;       /* 0x01 */
    float    vx;             /* m/s, forward (+X) */
    float    vy;             /* m/s, left (+Y) */
    float    wz;             /* rad/s, CCW (+Z) */
    uint8_t  drive_mode_id;  /* RM_DriveMode_t */
    uint8_t  e_stop;         /* 1 = force immediate stop */
    uint16_t crc16;          /* CRC16-CCITT over first 17 bytes */
} RM_CmdFrame_t;

/** RoboMaster Type A -> Pi (30 bytes, Little-Endian) */
typedef struct __attribute__((packed)) {
    uint8_t  head0;            /* 0xAA */
    uint8_t  head1;            /* 0x55 */
    uint8_t  msg_type;         /* 0x02 */
    float    pitch_rad;        /* MPU6500 AHRS pitch (rad), for QAG-Fusion++ IMU stabilization */
    float    roll_rad;         /* MPU6500 AHRS roll (rad), for QAG-Fusion++ IMU stabilization */
    float    yaw_rad;          /* AHRS yaw (rad) */
    float    odom_vx;          /* M3508 FK forward velocity (m/s) */
    float    odom_vy;          /* M3508 FK lateral velocity (m/s) */
    float    odom_wz;          /* M3508 FK yaw rate (rad/s) */
    uint8_t  rc_override_flag; /* 1 if DR16 RC has taken manual override or E-stop */
    uint16_t crc16;            /* CRC16-CCITT over first 28 bytes */
} RM_FeedbackFrame_t;

typedef struct {
    float fl_rpm;  /* CAN ID 0x201: Front-Left  M3508 rotor target RPM */
    float fr_rpm;  /* CAN ID 0x202: Front-Right M3508 rotor target RPM */
    float rl_rpm;  /* CAN ID 0x203: Rear-Left   M3508 rotor target RPM */
    float rr_rpm;  /* CAN ID 0x204: Rear-Right  M3508 rotor target RPM */
} RM_MecanumWheelRPM_t;

/** CRC16-CCITT (poly 0x1021, init 0xFFFF) matching Python crc16_ccitt() */
static inline uint16_t rm_crc16_ccitt(const uint8_t *data, uint16_t len) {
    uint16_t crc = 0xFFFFU;
    for (uint16_t i = 0; i < len; ++i) {
        crc ^= ((uint16_t)data[i]) << 8;
        for (uint8_t b = 0; b < 8; ++b) {
            if (crc & 0x8000U) {
                crc = (uint16_t)((crc << 1) ^ 0x1021U);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

static inline bool rm_validate_cmd_frame(const RM_CmdFrame_t *frame) {
    if (!frame) return false;
    if (frame->head0 != RM_FRAME_HEAD0 || frame->head1 != RM_FRAME_HEAD1) return false;
    if (frame->msg_type != RM_MSG_TYPE_CMD) return false;
    uint16_t calc = rm_crc16_ccitt((const uint8_t *)frame, (uint16_t)(sizeof(RM_CmdFrame_t) - 2U));
    return calc == frame->crc16;
}

static inline void rm_finalize_feedback_frame(RM_FeedbackFrame_t *fb) {
    fb->head0 = RM_FRAME_HEAD0;
    fb->head1 = RM_FRAME_HEAD1;
    fb->msg_type = RM_MSG_TYPE_FEEDBACK;
    fb->crc16 = rm_crc16_ccitt((const uint8_t *)fb, (uint16_t)(sizeof(RM_FeedbackFrame_t) - 2U));
}

/**
 * @brief X-configuration Mecanum inverse kinematics -> 4x M3508 rotor RPM.
 * Note: Right-side motors are physically mirrored on standard RoboMaster chassis;
 * apply motor sign polarity in your CAN PID task if your wiring uses positive-CCW.
 */
static inline void rm_mecanum_ik_to_m3508_rpm(
    float vx,
    float vy,
    float wz,
    RM_MecanumWheelRPM_t *out_rpm
) {
    if (!out_rpm) {
        return;
    }
    if (!isfinite(vx) || !isfinite(vy) || !isfinite(wz)) {
        out_rpm->fl_rpm = out_rpm->fr_rpm = out_rpm->rl_rpm = out_rpm->rr_rpm = 0.0f;
        return;
    }

    const float k_geom = RM_HALF_WHEELBASE_X_M + RM_HALF_TRACK_Y_M;
    const float radps_to_rotor_rpm = (60.0f / (2.0f * 3.14159265f)) * RM_M3508_GEAR_RATIO;

    float w_fl = (vx - vy - k_geom * wz) / RM_WHEEL_RADIUS_M;
    float w_fr = (vx + vy + k_geom * wz) / RM_WHEEL_RADIUS_M;
    float w_rl = (vx + vy - k_geom * wz) / RM_WHEEL_RADIUS_M;
    float w_rr = (vx - vy + k_geom * wz) / RM_WHEEL_RADIUS_M;

    float rpm_fl = w_fl * radps_to_rotor_rpm;
    float rpm_fr = w_fr * radps_to_rotor_rpm;
    float rpm_rl = w_rl * radps_to_rotor_rpm;
    float rpm_rr = w_rr * radps_to_rotor_rpm;

    float peak = fabsf(rpm_fl);
    if (fabsf(rpm_fr) > peak) peak = fabsf(rpm_fr);
    if (fabsf(rpm_rl) > peak) peak = fabsf(rpm_rl);
    if (fabsf(rpm_rr) > peak) peak = fabsf(rpm_rr);

    if (peak > RM_MAX_MOTOR_RPM) {
        float scale = RM_MAX_MOTOR_RPM / peak;
        rpm_fl *= scale;
        rpm_fr *= scale;
        rpm_rl *= scale;
        rpm_rr *= scale;
    }

    out_rpm->fl_rpm = rpm_fl;
    out_rpm->fr_rpm = rpm_fr;
    out_rpm->rl_rpm = rpm_rl;
    out_rpm->rr_rpm = rpm_rr;
}

/**
 * @brief Top-level arbitration called inside 1 kHz chassis control task.
 * @param rc_sw_state  0=E-STOP(down), 1=MANUAL_RC(mid), 2=AUTO_PI(up); any other value -> E-STOP
 * @param now_ms       HAL_GetTick() in milliseconds
 * @param last_pi_ms   Timestamp of last valid CRC16 command from Raspberry Pi
 */
static inline bool rm_arbitrate_chassis_cmd(
    uint8_t rc_sw_state,
    uint32_t now_ms,
    uint32_t last_pi_ms,
    const RM_CmdFrame_t *pi_cmd,
    float rc_vx,
    float rc_vy,
    float rc_wz,
    RM_MecanumWheelRPM_t *out_rpm,
    uint8_t *out_rc_override_flag
) {
    if (!out_rpm) {
        return false;
    }

    /* Priority 1: Hardware E-Stop (or any invalid/corrupted DBUS switch value) */
    if (rc_sw_state != 1U && rc_sw_state != 2U) {
        out_rpm->fl_rpm = out_rpm->fr_rpm = out_rpm->rl_rpm = out_rpm->rr_rpm = 0.0f;
        if (out_rc_override_flag) *out_rc_override_flag = 1U;
        return false;
    }
    /* Priority 2: Manual DR16 RC Override */
    if (rc_sw_state == 1U) {
        rm_mecanum_ik_to_m3508_rpm(rc_vx, rc_vy, rc_wz, out_rpm);
        if (out_rc_override_flag) *out_rc_override_flag = 1U;
        return true;
    }
    /* Priority 3: Autonomous Raspberry Pi Mode (rc_sw_state == 2U) with 300ms Watchdog */
    if (out_rc_override_flag) *out_rc_override_flag = 0U;
    if (!pi_cmd || pi_cmd->e_stop != 0U || (now_ms - last_pi_ms) > RM_UART_WATCHDOG_MS
        || !isfinite(pi_cmd->vx) || !isfinite(pi_cmd->vy) || !isfinite(pi_cmd->wz)) {
        out_rpm->fl_rpm = out_rpm->fr_rpm = out_rpm->rl_rpm = out_rpm->rr_rpm = 0.0f;
        return false;
    }

    rm_mecanum_ik_to_m3508_rpm(pi_cmd->vx, pi_cmd->vy, pi_cmd->wz, out_rpm);
    return true;
}

#ifdef __cplusplus
}
#endif

#endif /* RM_A_UART_BRIDGE_H */
