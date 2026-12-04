"""
hw_bridge.py - laptop <-> ESP32 link for the voice assistant.

The laptop recognises speech and runs the safety FSM. The ESP32 owns the physical
outputs and has the final say: its E-stop, guard switch and host-watchdog act locally,
without waiting for the laptop. Hardware events are fed back into the FSM.
"""
import queue
import threading
import time

from esp32_audio import FrameParser

try:
    import serial
except ImportError:          # lets tests import this module without pyserial
    serial = None


class HardwareBridge:
    def __init__(self, port, baud=921600, boot_wait=2.0):
        # opening the port toggles DTR/RTS and resets a DevKit, so give it time to boot
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0.1)
        self.events = queue.Queue()
        self.state = {'es': 0, 'il': 1, 'run': 0, 'latched': 0}
        self.seen_status = False
        self.last_status = None              # time.monotonic() of the last S line
        self.parser = FrameParser()          # audio frames + text lines share this port
        self.audio_q = queue.Queue()         # float32 chunks @16 kHz, filled while mic is on
        self.mic_on = False
        self.mic_error = None
        self._lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()
        time.sleep(boot_wait)
        self.send('WD 1')                    # arm the ESP32's host watchdog

    def send(self, line):
        try:
            with self._lock:
                self.ser.write((line + '\n').encode('ascii', 'replace'))
        except Exception:
            pass

    def _reader(self):
        while self.running:
            try:
                data = self.ser.read(max(1, min(4096, getattr(self.ser, 'in_waiting', 0))))
            except Exception:
                break
            if not data:
                continue
            self.feed(data)

    def feed(self, data):
        """Split raw serial bytes into audio chunks and text lines (also used by tests)."""
        chunks, lines = self.parser.feed(data)
        for c in chunks:
            if self.audio_q.qsize() > 500:           # ~4 s: consumer is stuck, drop oldest
                try:
                    self.audio_q.get_nowait()
                except queue.Empty:
                    pass
            self.audio_q.put(c)
        for line in lines:
            self._parse(line)

    def mic(self, on):
        """Start/stop the ESP32 audio stream. The board also stops it if the host goes silent."""
        self.mic_on = bool(on)
        if on:
            self.parser.reset_stats()
        self.send('MIC 1' if on else 'MIC 0')

    def _parse(self, line):
        p = line.split()
        if not p:
            return
        if p[0] == 'S' and len(p) >= 5:
            try:
                es, il, run, latched = (int(x) for x in p[1:5])
            except ValueError:
                return
            old = dict(self.state)
            self.state = {'es': es, 'il': il, 'run': run, 'latched': latched}
            if not self.seen_status or es != old['es']:
                self.events.put('ES%d' % es)
            if not self.seen_status or il != old['il']:
                self.events.put('IL%d' % il)
            self.seen_status = True
            self.last_status = time.monotonic()
        elif p[0] == 'RST':
            self.events.put('RST')
        elif p[0] == 'WDOG':
            self.events.put('WDOG')
        elif p[0] == 'MICERR':
            self.mic_error = 'ESP32 could not start the I2S microphone'

    def status_age(self):
        """Seconds since the last S status line (inf if none has arrived)."""
        return float('inf') if self.last_status is None else time.monotonic() - self.last_status

    def poll(self):
        out = []
        while not self.events.empty():
            out.append(self.events.get())
        return out

    def close(self):
        self.running = False
        try:
            self.send('STOP')
            self.ser.close()
        except Exception:
            pass


LINK_TIMEOUT_S = 1.0     # firmware sends S every 200 ms; 5 missed lines = link lost


class HardwareSync:
    """Pushes FSM state out to the hardware and pulls hardware events into the FSM."""

    LED = {'IDLE': 'G', 'LISTENING': 'B', 'AWAIT_CONFIRM': 'B', 'COOLDOWN': 'Y', 'LOCKOUT': 'R'}

    def __init__(self, fsm, bridge):
        self.fsm, self.bridge = fsm, bridge
        self.sent = {}
        self.message = 'Say Hey Machina'
        self.t_ka = 0
        self.log = []
        self.link_ok = True

    def _send_if_changed(self, key, value, line):
        if self.sent.get(key) != value:
            self.sent[key] = value
            self.bridge.send(line)

    def step(self, now_ms):
        events = []
        for ev in self.bridge.poll():
            if ev == 'ES1':
                events += self.fsm.set_estop(True, now_ms)
            elif ev == 'ES0':
                events += self.fsm.set_estop(False, now_ms)
            elif ev == 'IL1':
                events += self.fsm.set_interlock(True, now_ms)
            elif ev == 'IL0':
                events += self.fsm.set_interlock(False, now_ms)
            elif ev == 'RST':
                events += self.fsm.reset(now_ms)
            elif ev == 'WDOG':
                events += self.fsm.hardware_fault('ESP32 watchdog stopped the motor', now_ms)

        # serial link silent after it had been up -> the board's own watchdog will
        # cut the motor within 1.5 s; mirror that here and stop commanding it.
        if self.bridge.seen_status:
            if self.bridge.status_age() > LINK_TIMEOUT_S:
                if self.link_ok:
                    self.link_ok = False
                    events += self.fsm.hardware_fault('Link to ESP32 lost - motor off', now_ms)
            else:
                self.link_ok = True

        s = self.fsm.status()
        run = s['speed'] if (s['motor_on'] and not s['estop'] and not s['interlock_open']
                             and self.link_ok) else 0
        self._send_if_changed('run', run, 'RUN %d' % run if run else 'STOP')
        self._send_if_changed('led', self.LED.get(s['state'], 'X'), 'LED %s' % self.LED.get(s['state'], 'X'))
        line1 = s['state'] if not run else 'RUN %d/5' % run
        text = ('%s|%s' % (line1, self.message)).encode('ascii', 'replace').decode()[:60]
        self._send_if_changed('oled', text, 'OLED ' + text)

        if now_ms - self.t_ka >= 400:        # keep the ESP32 watchdog fed
            self.t_ka = now_ms
            self.bridge.send('KA')
        return events
