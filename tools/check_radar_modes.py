"""
No-hardware checks for the C4001 driver and the flight-state radar modes.

    python tools/check_radar_modes.py        (prints PASS / FAIL, exit code 1 on failure)

Covers: C4001 register decoding, the driver's mode switching against a simulated sensor,
GROUND / FLIGHT / HOVER / NO FC detection from FC telemetry, and the "still person"
confirmation (settle time, dropouts, someone moving on the LD2450).
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
import sensors.c4001_radar as c4m
from sensors.c4001_radar import (C4001Sensor, C4001Data, EXIST_MODE, SPEED_MODE,
                                 parse_result, parse_status, parse_uart_line)
from sensors.ld2450_radar import PresenceData, RadarTarget
from pipeline.radar_modes import RadarArbiter, GROUND, FLIGHT, HOVER, NO_FC

failures = []


def check(name, cond):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")
    if not cond:
        failures.append(name)


class FakeBus:
    """Simulated C4001 on I2C: STATUS, CTRL0/CTRL1 and the RESULT registers."""

    def __init__(self, mode=SPEED_MODE, running=True):
        self.mode, self.running, self.toggles = mode, running, 0
        self.present = True

    def read_i2c_block_data(self, addr, reg, n):
        if reg == c4m.REG_STATUS:
            return [0x80 | (self.mode << 1) | int(self.running)]
        if reg == c4m.REG_RESULT:
            if self.mode == EXIST_MODE:
                return [int(self.present)] + [0] * 6
            # 1 target at 2.50 m, speed -0.30 m/s, energy 1200
            rng, spd = 250, (-30) & 0xFFFF
            return [1, rng & 0xFF, rng >> 8, spd & 0xFF, spd >> 8, 1200 & 0xFF, 1200 >> 8]
        raise OSError(121, "Remote I/O error")

    def write_i2c_block_data(self, addr, reg, data):
        if reg == c4m.REG_CTRL0 and data[0] == c4m.CMD_START:
            self.running = True
        if reg == c4m.REG_CTRL1 and data[0] == c4m.CMD_CHANGE_MODE:
            self.mode ^= 1
            self.toggles += 1

    def close(self):
        pass


def test_decoding():
    print("[1] C4001 register decoding")
    check("status bits", parse_status(0x83) == (True, 1, True) and parse_status(0x80) == (False, 0, True))
    check("EXIST presence", parse_result(EXIST_MODE, [1, 0, 0, 0, 0, 0, 0])[0] is True)
    check("EXIST absence", parse_result(EXIST_MODE, [0] * 7)[0] is False)
    p, r, v, e = parse_result(SPEED_MODE, [1, 0xFA, 0x00, 0xE2, 0xFF, 0xB0, 0x04])
    check("SPEED target 2.50 m, -0.30 m/s, energy 1200", p and r == 2.5 and v == -0.3 and e == 1200)
    check("SPEED no target", parse_result(SPEED_MODE, [0] * 7)[0] is False)


class FakeSerial:
    """Simulated C4001 on UART: prints a line per read in its current mode and obeys
    sensorStop / setRunApp / sensorStart. needs_crlf: ignores commands without CR LF."""

    def __init__(self, mode=SPEED_MODE, needs_crlf=False, silent=False):
        self.mode, self.needs_crlf, self.silent = mode, needs_crlf, silent
        self.present, self.pending, self.running = True, None, not silent
        self.sent = []
        self.in_waiting = 0

    def read(self, n):
        time.sleep(0.02)
        if not self.running:
            return b""
        if self.mode == EXIST_MODE:
            return f"$DFHPD,{int(self.present)}, , , *\r\n".encode()
        return b"$DFDMD,1,0,2.50,-0.30,1200,0,0*\r\n"

    def write(self, data):
        cmd = data.decode()
        self.sent.append(cmd)
        if self.needs_crlf and not cmd.endswith("\r\n"):
            return
        cmd = cmd.strip()
        if cmd == "sensorStop":
            self.running = False
        elif cmd.startswith("setRunApp "):
            self.pending = int(cmd.split()[1])
        elif cmd == "sensorStart":
            if self.pending is not None:
                self.mode, self.pending = self.pending, None
            self.running = True

    def close(self):
        pass


def test_uart():
    print("[2u] C4001 UART lines and driver against a simulated sensor")
    check("EXIST line present", parse_uart_line("$DFHPD,1, , , *") == (EXIST_MODE, True, 0.0, 0.0, 0))
    check("EXIST line absent", parse_uart_line("$DFHPD,0, , , *")[1] is False)
    check("SPEED line", parse_uart_line("$DFDMD,1,0,2.50,-0.30,1200,0,0*") == (SPEED_MODE, True, 2.5, -0.3, 1200))
    check("SPEED no target", parse_uart_line("$DFDMD,0, , , , , , *")[1] is False)
    check("other text ignored", parse_uart_line("Done") is None and parse_uart_line("") is None)
    cfg = Config()
    cfg.demo_mode, cfg.c4001_enabled, cfg.c4001_interface = False, True, "uart"
    real_open, real_retry, real_silent = c4m._open_serial, c4m._UART_RETRY_S, c4m._UART_SILENT_S
    c4m._UART_RETRY_S, c4m._UART_SILENT_S = 0.3, 0.5
    try:
        port = FakeSerial(mode=SPEED_MODE)
        c4m._open_serial = lambda p, b: port
        s = C4001Sensor(cfg)
        check("initialize opens the port", s.initialize() and s.is_online)
        s.request_mode(SPEED_MODE)
        time.sleep(0.2)
        d = s.get_data()
        check("SPEED data read", d is not None and d.mode == SPEED_MODE and d.range_m == 2.5)
        s.request_mode(EXIST_MODE)
        time.sleep(0.8)
        d = s.get_data()
        check("mode switched to EXIST (commands as DFRobot sends them)",
              d is not None and d.mode == EXIST_MODE and d.present
              and "setRunApp 0" in port.sent and "saveConfig" in port.sent)
        port.present = False
        time.sleep(0.2)
        check("EXIST absence read", s.get_data().present is False)
        s.shutdown()

        port = FakeSerial(mode=EXIST_MODE, needs_crlf=True)
        c4m._open_serial = lambda p, b: port
        s = C4001Sensor(cfg)
        s.initialize()
        s.request_mode(SPEED_MODE)
        time.sleep(1.5)
        d = s.get_data()
        check("sensor needing CR LF: switched on the retry",
              d is not None and d.mode == SPEED_MODE and "setRunApp 1\r\n" in port.sent)
        s.shutdown()

        port = FakeSerial(mode=EXIST_MODE, silent=True)
        c4m._open_serial = lambda p, b: port
        s = C4001Sensor(cfg)
        s.initialize()
        time.sleep(1.0)
        check("silent sensor: sensorStart sent, then data", "sensorStart" in port.sent
              and s.get_data() is not None)
        s.shutdown()

        def no_port(p, b):
            raise c4m.serial.SerialException("could not open port /dev/ttyAMA5")
        c4m._open_serial = no_port
        check("missing port -> offline, no exception", C4001Sensor(cfg).initialize() is False)
    finally:
        c4m._open_serial, c4m._UART_RETRY_S, c4m._UART_SILENT_S = real_open, real_retry, real_silent


def test_driver():
    print("[2] C4001 driver (I2C) against a simulated sensor")
    cfg = Config()
    cfg.demo_mode, cfg.c4001_enabled, cfg.c4001_poll_hz = False, True, 20
    cfg.c4001_interface = "i2c"
    bus = FakeBus(mode=SPEED_MODE, running=False)
    c4m._open_bus, real_open = (lambda n: bus), c4m._open_bus
    c4m._MODE_CHANGE_S, real_wait = 0.05, c4m._MODE_CHANGE_S
    try:
        s = C4001Sensor(cfg)
        check("initialize finds the sensor", s.initialize() and s.is_online)
        check("stopped sensor gets started", bus.running)
        time.sleep(0.2)
        d = s.get_data()
        check("SPEED data read", d is not None and d.mode == SPEED_MODE and d.range_m == 2.5)
        s.request_mode(EXIST_MODE)
        time.sleep(0.3)
        d = s.get_data()
        check("mode switched to EXIST with one toggle", d is not None and d.mode == EXIST_MODE
              and d.present and bus.toggles == 1)
        bus.present = False
        time.sleep(0.2)
        check("EXIST absence read", s.get_data().present is False)
        s.shutdown()
        bad = C4001Sensor(cfg)
        c4m._open_bus = lambda n: (_ for _ in ()).throw(OSError(2, "No such file"))
        check("missing sensor -> offline, no exception", bad.initialize() is False and not bad.is_online)
        cfg.c4001_enabled = False
        check("disabled -> not started", C4001Sensor(cfg).initialize() is False)
    finally:
        c4m._open_bus, c4m._MODE_CHANGE_S = real_open, real_wait


LEVEL = dict(armed=True, alt_m=3.0, climb_ms=0.0, roll=1.0, pitch=-1.0,
             roll_rate=2.0, pitch_rate=2.0, yaw_rate=3.0, sats=0, speed_kmh=0.0)


def test_flight_states():
    print("[3] Flight state from FC telemetry")
    cfg = Config()
    a = RadarArbiter(cfg)
    f = a.flight
    check("no FC link -> NO FC", f.update({}, False, 0.0) == NO_FC)
    check("disarmed -> GROUND", f.update(dict(LEVEL, armed=False), True, 1.0) == GROUND)
    check("armed + calm, before settle -> FLIGHT", f.update(LEVEL, True, 2.0) == FLIGHT)
    check("calm for 1.9 s -> still FLIGHT", f.update(LEVEL, True, 3.9) == FLIGHT)
    check("calm for 2 s -> HOVER", f.update(LEVEL, True, 4.0) == HOVER)
    check("tilt 7 deg stays HOVER (exit margin)", f.update(dict(LEVEL, roll=7.0), True, 5.0) == HOVER)
    check("tilt 10 deg -> FLIGHT", f.update(dict(LEVEL, roll=10.0), True, 6.0) == FLIGHT)
    check("calm again needs a new settle", f.update(LEVEL, True, 6.5) == FLIGHT
          and f.update(LEVEL, True, 8.4) == FLIGHT and f.update(LEVEL, True, 8.6) == HOVER)
    check("climbing 1 m/s -> FLIGHT", f.update(dict(LEVEL, climb_ms=1.0), True, 9.0) == FLIGHT)
    f2 = RadarArbiter(cfg).flight
    f2.update(dict(LEVEL, alt_m=0.1), True, 0.0)
    check("below hover_min_alt_m never HOVER", f2.update(dict(LEVEL, alt_m=0.1), True, 5.0) == FLIGHT)
    f3 = RadarArbiter(cfg).flight
    gps = dict(LEVEL, sats=8, speed_kmh=10.0)
    f3.update(gps, True, 0.0)
    check("GPS fix + 10 km/h never HOVER", f3.update(gps, True, 5.0) == FLIGHT)
    f4 = RadarArbiter(cfg).flight
    f4.update(dict(LEVEL, yaw_rate=40.0), True, 0.0)
    check("yawing 40 deg/s never HOVER", f4.update(dict(LEVEL, yaw_rate=40.0), True, 5.0) == FLIGHT)


def _c4(present, mode_since, now, mode=EXIST_MODE):
    return C4001Data(mode, present, mode_since=mode_since, timestamp=now)


def test_still_person():
    print("[4] Radar trust, C4001 mode and still-person confirmation")
    cfg = Config()
    a = RadarArbiter(cfg)
    v = a.update(dict(LEVEL, roll=20.0), True, None, _c4(True, 0.0, 0.0, SPEED_MODE), 0.0)
    check("FLIGHT: radar not trusted, C4001 -> SPEED", not v.trusted and v.c4001_mode == SPEED_MODE)
    a.update(LEVEL, True, None, None, 1.0)
    v = a.update(LEVEL, True, None, None, 3.0)
    check("HOVER: radar trusted, C4001 -> EXIST", v.state == HOVER and v.trusted and v.c4001_mode == EXIST_MODE)
    # Sensor reaches EXIST mode at t=4.5; settle 3 s -> counting starts at 7.5.
    t, last = 4.5, None
    while t <= 20.0:
        last = a.update(LEVEL, True, None, _c4(True, 4.5, t), t)
        if t == 7.0:
            check("presence ignored while settling", last.still_s == 0.0)
        if t == 15.0:
            check("7.5 s of presence: not yet confirmed", not last.still_person)
        if t == 16.0:
            check("8.5 s of presence: STILL PERSON", last.still_person)
        t = round(t + 0.5, 1)
    check("0.6 s dropout keeps the count", a.update(LEVEL, True, None, _c4(False, 4.5, 20.6), 20.6).still_person)
    v = a.update(LEVEL, True, None, _c4(False, 4.5, 21.5), 21.5)
    check("1.5 s dropout resets", v.still_s == 0.0 and not v.still_person)
    walker = PresenceData([RadarTarget(100, 2000, 40, 100)], 22.0)
    for t in (22.0, 26.0, 31.0):
        v = a.update(LEVEL, True, walker, _c4(True, 4.5, t), t)
    check("LD2450 someone moving: moving_person, not still", v.moving_person and not v.still_person)
    v = a.update(LEVEL, True, None, _c4(True, 4.5, 32.5), 32.5)
    check("one empty LD2450 frame: still moving (2 s hold)", v.moving_person and not v.still_person)
    v = a.update(LEVEL, True, None, _c4(True, 4.5, 33.5), 33.5)
    check("2.5 s with nobody moving: still person again", not v.moving_person and v.still_person)
    v = a.update(dict(LEVEL, roll=20.0), True, walker, _c4(True, 4.5, 34.0), 34.0)
    check("back to FLIGHT: nothing reported", not v.trusted and not v.moving_person
          and not v.still_person and v.still_s == 0.0)
    b = RadarArbiter(cfg)
    for t in range(0, 13):
        v = b.update({}, False, None, _c4(True, 0.0, float(t)), float(t))
    check("NO FC (bench) with radar_trust_without_fc: confirms", v.state == NO_FC and v.still_person)
    cfg2 = Config()
    cfg2.radar_trust_without_fc = False
    v = RadarArbiter(cfg2).update({}, False, None, _c4(True, 0.0, 20.0), 20.0)
    check("NO FC with radar_trust_without_fc=False: ignored", not v.trusted and not v.still_person)


def test_osd():
    print("[5] OSD shows the radar state and the casualty banner")
    import numpy as np
    from display.osd import OSDRenderer, DrawList
    cfg = Config()
    osd = OSDRenderer(cfg)
    W, H = cfg.display_width, cfg.display_height
    gray = np.full((H // 4, W // 4), 60, np.uint8)
    dl = DrawList()
    osd.layout(dl, gray, W, H, [], flight_state=HOVER, radar_trusted=True, still_person=True, still_s=9)
    sigs = " ".join(str(op[0]) for op in dl.ops)
    check("RDR line drawn", "RDR   HOVER  C4 9" in sigs)
    check("POSSIBLE CASUALTY banner", "POSSIBLE CASUALTY" in sigs)


if __name__ == "__main__":
    test_decoding()
    test_driver()
    test_uart()
    test_flight_states()
    test_still_person()
    try:
        test_osd()
    except Exception as e:     # OSD API differs: report, don't hide it
        check(f"OSD check ran ({type(e).__name__}: {e})", False)
    print("PASS" if not failures else f"FAIL ({len(failures)}): {failures}")
    sys.exit(1 if failures else 0)
