# Command -> FSM -> hardware path (as built)

Verified by **unit tests with a fake serial bridge** (`tests/test_hw_sync.py`) and by reading the
firmware source. **Not verified by this pass on the physical rig** - that needs you (checklist at the end).

## Signal chain

```
mic -> features.prepare -> DS-CNN -> smoothing(3) -> IntentFSM -> HardwareSync -> serial -> ESP32 -> pins
```

| FSM result | Line sent (115200, newline) | ESP32 action | Pin(s) |
|---|---|---|---|
| START/RESUME accepted after CONFIRM | `RUN 1..5` (speed, default 3) | `motorRun(n)`: IN1 HIGH, IN2 LOW, PWM duty {90,130,165,205,255}, **then** relay ON | GPIO16, 17, 27 (PWM), 32 (relay, active LOW) |
| HALT / PAUSE accepted | `STOP` | `motorOff()`: relay OFF **first**, PWM 0, IN1/IN2 LOW | 32, 27, 16, 17 |
| FASTER / SLOWER accepted | `RUN n+1` / `RUN n-1` | same as RUN | PWM on 27 |
| any FSM event with a tone | `BEEP A/R/P/L/K` | buzzer pattern | GPIO23 |
| state change | `LED G/B/Y/R` | RGB LED (not wired yet - harmless) | 18, 19, 33 |
| state/message | `OLED line1\|line2` | display | I2C 21/22 |
| every 400 ms | `KA` | feeds the 1.5 s host watchdog | - |

Physical wiring: adapter+ -> relay K1 COM -> K1 NO -> L298N 12V; adapter- -> L298N GND -> ESP32 GND.
Motor on **OUT3/OUT4**; the firmware's `PIN_IN1/IN2/ENA` (16/17/27) are physically connected to the
L298N header pins **IN3/IN4/ENB** (names differ, GPIOs are the same). ENB jumper removed.

## What can and cannot move the motor

* Only `IntentFSM` events reach `HardwareSync.step()`. The Heard/Outcome text comes from
  `src/display.py`, which has no hardware access (test: `test_firmware_pause_does_not_run_and_display_only_never_sends_run`).
* START/RESUME: wake -> command (3 of 5 windows >= threshold) -> **separate CONFIRM** within 3 s -> guard
  re-checked at that instant -> `RUN`. A prompt alone sends no `RUN` (test_start_confirm_reaches_run...).
* HALT/PAUSE: no confirm; `STOP` is sent on the next UI tick (<= 40 ms) after acceptance.
* Unknown / silence / below-threshold / conflicting votes / command-before-wake: no FSM acceptance, so no line.

## Safety behaviour, each with a test

| Condition | Result |
|---|---|
| E-stop pressed (ESP32 sees it itself) | firmware latches + `motorOff()` immediately, no laptop involved; laptop gets `ES1` -> FSM LOCKOUT, `STOP` |
| Reset button while E-stop held | firmware refuses (error beep); laptop `reset()` also refuses (`reset_refused`) |
| Voice / `W` push-to-talk / injected keys during LOCKOUT | ignored / refused |
| Guard opened while running | firmware `motorOff()`; laptop `IL1` -> FSM stops, `STOP` |
| Guard open at CONFIRM time | rejected (`rejected_interlock`) |
| ESP32 watchdog fired (`WDOG`) | **new:** FSM mirrors motor-off (`hardware_fault`), needs fresh wake+command+CONFIRM |
| Serial status silent > 1 s | **new:** FSM `hardware_fault`, `STOP` sent, no auto-restart when link returns |
| Laptop crashes / cable pulled | firmware watchdog stops the motor within 1.5 s (armed by `WD 1`) |

## Honest limits

* The E-stop is a **tactile normally-open button read by firmware**, not a hardwired series contact in the
  motor supply. It is fast and independent of the laptop, but if the ESP32 hangs it cannot cut power. A
  production version needs an NC contact in series with the relay coil / motor supply.
* A cut E-stop wire does not trip it (normally open). Demo deviation, already noted in `pin_map.md`.
* Firmware was **not compiled** in this pass (no `arduino-cli`); `tests/test_config_sync.py` only checks that
  its constants match `config.h` and the Python FSM.
* Nothing here is a certified safety function (see `00-scope.md`).

## Physical checklist (you)

1. `PING` -> `PONG` in Serial Monitor; then close it.
2. `python demo\live_demo_hw.py --port COM3 --no-voice` : keys 1,2,3 (wake, start, confirm) -> motor runs; key 4 or 5 -> stops.
3. Press E-stop while running -> stops instantly, LED/UI LOCKOUT; press Reset **while still holding** E-stop -> refused; release, Reset -> armed.
4. Pull the guard jumper while running -> stops; try START -> refused.
5. Unplug USB while running -> stops within ~1.5 s.
6. Repeat 2 with your voice. Report what happened; do not assume it from this document.
