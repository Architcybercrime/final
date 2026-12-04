// config.h - single source of truth for pins, thresholds and timings.
// Target: ESP32 DevKit V1 (classic ESP32). The earlier ESP32-S3 plan is retired.
//
// STATUS: edge_actuator.ino currently carries its own copy of the pin and duty
// constants (it is the actuator firmware; recognition runs on the laptop).
// tests/test_config_sync.py parses BOTH files and src/intent_fsm.py and fails if
// pins, duty table, vote count, threshold or timings drift apart.
//
// Pins 0/2/5/12/15 are strapping pins and are deliberately unused.

#pragma once

// ---------------------------------------------------------------- AUDIO
// Recognition runs on the laptop microphone today (16 kHz mono, 1 s window).
// INMP441 path: ESP32 streams audio over USB serial (MIC 1), laptop runs the model.
// edge_actuator.ino carries the same pins/shift (USE_MIC); tests keep them in sync.
#define SAMPLE_RATE        16000
#define WINDOW_MS          1000
#define STRIDE_MS           100   // laptop demo hop (live_demo.py --stride-ms)
#define I2S_SCK_PIN         26    // BCLK  (INMP441)
#define I2S_WS_PIN          25    // LRCL  (INMP441)
#define I2S_SD_PIN          34    // DOUT  (INMP441, input-only pin)
#define INMP441_SHIFT       14    // >> 14 (11 clipped real speech); must equal MIC_SHIFT in the .ino

// ---------------------------------------------------------------- RELAY (verified)
// Active LOW module: GPIO LOW energises K1. Power path: adapter+ -> K1 COM,
// K1 NO -> L298N 12V. K1 NC stays empty. Relay is cut FIRST on every stop.
#define RELAY_ACTIVE_LOW   1
#define RELAY_1_PIN        32

// ---------------------------------------------------------------- MOTOR (L298N)
// NOTE: the firmware names these IN1/IN2/ENA. On the built rig the same three
// GPIOs are wired to the L298N header pins IN3 / IN4 / ENB (motor on OUT3/OUT4).
#define MOTOR_IN1_PIN      16
#define MOTOR_IN2_PIN      17
#define MOTOR_ENA_PIN      27   // PWM speed
#define MOTOR_PWM_FREQ     2000
#define MOTOR_PWM_BITS     8

#define SPEED_MIN          1
#define SPEED_MAX          5
#define SPEED_DEFAULT      3
// duty cycle per speed step (index 0 = stopped)
#define SPEED_DUTY_TABLE   {0, 90, 130, 165, 205, 255}

// ---------------------------------------------------------------- FEEDBACK
#define BUZZER_PIN         23
#define LED_R_PIN          18
#define LED_G_PIN          19
#define LED_B_PIN          33
#define OLED_SDA_PIN       21
#define OLED_SCL_PIN       22
#define OLED_ADDR          0x3C

// ---------------------------------------------------------------- SAFETY IN
// Demo deviation: the tactile E-stop is normally OPEN (pressed = tripped), so a
// cut wire does NOT trip it. A production build uses a normally-closed latching
// button. Guard: wire to GND = closed, pulled out = OPEN.
#define ESTOP_PIN           4
#define BTN_RESET_PIN      14
#define GUARD_PIN          13

// ---------------------------------------------------------------- DECISION
// Mirrors src/intent_fsm.py Config exactly (enforced by tests).
#define CONF_THRESHOLD     0.85f  // FSM default. Demo may pass --threshold lower; see README.
#define VOTE_N             3      // need N agreeing windows
#define VOTE_M             5      // out of the last M windows
#define CMD_WINDOW_MS      3000   // listening window opened by wake word
#define CONFIRM_TIMEOUT_MS 3000   // time allowed to say CONFIRM
#define REFRACTORY_MS      1000   // ignore all input after an actuation
#define MAX_REJECTS        3      // consecutive rejects before cooldown
#define COOLDOWN_MS        10000  // anti-babble mute period

// ---------------------------------------------------------------- SYSTEM
#define SERIAL_BAUD        921600   // 115200 is too slow for 16 kHz audio (320 kbit/s)
#define HOST_WATCHDOG_MS   1500   // motor stops if the laptop is silent this long

// ---------------------------------------------------------------- CLASSES
// Names only: today the laptop FSM works on label NAMES from models/labels.json
// (alphabetical), so no index coupling exists. If recognition ever moves on-device,
// this enum order MUST be generated from labels.json, not hand-kept.
enum CommandId {
  CMD_START = 0,
  CMD_HALT,
  CMD_PAUSE,
  CMD_RESUME,
  CMD_FASTER,
  CMD_SLOWER,
  CMD_CONFIRM,
  CMD_CANCEL,
  CMD_UNKNOWN,
  CMD_SILENCE,
  CMD_COUNT
};

// Commands that start or increase motion require a CONFIRM handshake.
#define REQUIRES_CONFIRM(c) ((c) == CMD_START || (c) == CMD_RESUME)
// Commands blocked while the guard-door interlock is open.
#define BLOCKED_BY_INTERLOCK(c) ((c) == CMD_START || (c) == CMD_RESUME || (c) == CMD_FASTER)
