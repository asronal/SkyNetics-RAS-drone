"""
DFRobot C4001 24 GHz mmWave presence sensor (UART, or I2C)

Role on the drone: confirm a person who is NOT moving (an unconscious casualty) while the
drone hovers. The HLK-LD2450 only tracks people who move; the C4001 also reports a
person who stays still (breathing / micro-motion), but only while the sensor itself is
still — so the pipeline uses it during a steady hover only (pipeline/radar_modes.py).

The sensor has two modes, switched automatically by the pipeline:
  EXIST  presence yes/no, including people who stay still — used in HOVER / on the ground
  SPEED  range (m), speed (m/s) and energy of one moving target — used in FLIGHT
         (shown for information; fusion ignores radar while the drone moves)

Wiring — UART (default, config.c4001_interface = "uart"), Pi UART5:
  /boot/firmware/config.txt: dtoverlay=uart5   (reboot) → /dev/ttyAMA5
  C4001 D/T (its TX) → GPIO13 / Pin 33 (UART5 RX)
  C4001 C/R (its RX) → GPIO12 / Pin 32 (UART5 TX)
  C4001 +            → 3.3 V (Pin 17)  NOT 5 V: its TX would then drive 5 V into the Pi
  C4001 −            → GND (Pin 34 or 30)
  Board switch on UART. 9600 baud (config.c4001_baud).

Wiring — I2C (config.c4001_interface = "i2c"): D/T → SDA Pin 3, C/R → SCL Pin 5 (shared
with the MLX90640), + → 3.3 V Pin 17, switch on I2C, address 0x2A/0x2B (`i2cdetect -y 1`).

Protocol (from DFRobot's own library, DFRobot_C4001.py):
  UART  text lines. EXIST: "$DFHPD,<0|1>, , , *". SPEED: "$DFDMD,<n>,<?>,<range m>,
        <speed m/s>,<energy>,...". Mode change: sensorStop, setRunApp <0|1>, saveConfig,
        sensorStart. The mode is read back from which line type the sensor sends.
  I2C   0x00 STATUS  bit0 = running, bit1 = mode (0 EXIST, 1 SPEED), bit7 = initialised
        0x01 CTRL0   0x55 start, 0x33 stop
        0x02 CTRL1   0x3B toggle mode (takes ~1.5 s)
        0x10 RESULT  EXIST: bit0 = presence. SPEED: 7 bytes = count, range (int16, cm),
                     speed (int16, cm/s), energy (uint16)
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

import serial

logger = logging.getLogger("c4001")

EXIST_MODE = 0
SPEED_MODE = 1
MODE_NAMES = {EXIST_MODE: "EXIST", SPEED_MODE: "SPEED"}

REG_STATUS = 0x00
REG_CTRL0 = 0x01
REG_CTRL1 = 0x02
REG_RESULT = 0x10

CMD_START = 0x55
CMD_CHANGE_MODE = 0x3B
_MODE_CHANGE_S = 1.5     # the sensor's own time to switch (DFRobot library waits this long)

# Results older than this mean the sensor stopped answering — report nothing. The UART
# output rate isn't documented, so allow more there than for the 5 Hz I2C polling.
_STALE_S = {"i2c": 1.0, "uart": 3.0}
_UART_RETRY_S = 3.0      # wait for the new line type before re-sending a mode change
_UART_SILENT_S = 5.0     # no output this long → send sensorStart and warn


@dataclass
class C4001Data:
    mode: int                 # EXIST_MODE or SPEED_MODE
    present: bool             # someone there (EXIST: moving or still; SPEED: a moving target)
    range_m: float = 0.0      # SPEED mode only
    speed_ms: float = 0.0     # SPEED mode only (+ approaching)
    energy: int = 0           # SPEED mode only
    mode_since: float = 0.0   # time.time() the sensor entered `mode` (settle timing)
    timestamp: float = 0.0

    @property
    def mode_name(self) -> str:
        return MODE_NAMES.get(self.mode, "?")


def _int16(lo: int, hi: int) -> int:
    v = lo | (hi << 8)
    return v - 0x10000 if v & 0x8000 else v


def parse_status(b: int):
    """I2C STATUS byte -> (running, mode, initialised)."""
    return bool(b & 0x01), (b >> 1) & 0x01, bool(b & 0x80)


def parse_result(mode: int, r) -> tuple:
    """I2C RESULT bytes (7 read from 0x10) -> (present, range_m, speed_ms, energy)."""
    if mode == EXIST_MODE:
        return bool(r[0] & 0x01), 0.0, 0.0, 0
    if r[0] < 1:
        return False, 0.0, 0.0, 0
    return True, _int16(r[1], r[2]) / 100.0, _int16(r[3], r[4]) / 100.0, r[5] | (r[6] << 8)


def parse_uart_line(line: str):
    """One UART output line -> (mode, present, range_m, speed_ms, energy), or None."""
    i = line.find("$DFHPD")
    if i >= 0:
        f = line[i + 7:].split(",")
        return EXIST_MODE, f[0].strip() == "1", 0.0, 0.0, 0
    i = line.find("$DFDMD")
    if i < 0:
        return None
    f = [x.strip() for x in line[i + 7:].split(",")]

    def num(k, typ):
        try:
            return typ(float(f[k]))
        except (ValueError, IndexError):
            return typ(0)

    if num(0, int) < 1:
        return SPEED_MODE, False, 0.0, 0.0, 0
    return SPEED_MODE, True, num(2, float), num(3, float), num(4, int)


def _open_bus(bus_no: int):
    try:
        from smbus2 import SMBus
    except ImportError:
        from smbus import SMBus      # python3-smbus (Raspberry Pi OS)
    return SMBus(bus_no)


def _open_serial(port: str, baud: int):
    return serial.Serial(port=port, baudrate=baud, timeout=0.2)


class C4001Sensor:
    """Reads the C4001 on its own thread; the pipeline reads get_data() and asks for a
    mode with request_mode(). A mode change runs on that thread (it takes ~0.5-1.5 s)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.iface = getattr(cfg, "c4001_interface", "uart").lower()
        self.addr = cfg.c4001_i2c_addr
        self._bus = None
        self._port = None
        self._data: Optional[C4001Data] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._online = False
        self._mode: Optional[int] = EXIST_MODE   # UART: None until the first line
        self._mode_since = time.time()
        self._wanted = EXIST_MODE
        self._next_switch = 0.0     # time.monotonic() before which no mode change is tried

    # ── Public API ────────────────────────────────────────────────
    def initialize(self) -> bool:
        if not self.cfg.c4001_enabled:
            return False
        if self.cfg.demo_mode:
            self._start(self._demo_loop)
            logger.info("[C4001] Demo mode — synthetic presence data")
            return True
        if self.iface == "uart":
            return self._init_uart()
        return self._init_i2c()

    def request_mode(self, mode: int):
        """Ask for EXIST_MODE or SPEED_MODE; applied by the sensor thread."""
        self._wanted = mode

    def get_data(self) -> Optional[C4001Data]:
        with self._lock:
            d = self._data
        if d is None or time.time() - d.timestamp > _STALE_S.get(self.iface, 1.0):
            return None
        return d

    def shutdown(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self._close()
        self._online = False

    @property
    def is_online(self) -> bool:
        return self._online

    # ── Common ────────────────────────────────────────────────────
    def _start(self, target):
        self._online = True
        self._running = True
        self._thread = threading.Thread(target=target, daemon=True, name="c4001")
        self._thread.start()

    def _close(self):
        for h in (self._bus, self._port):
            if h is not None:
                try:
                    h.close()
                except Exception:
                    pass
        self._bus = self._port = None

    def _publish(self, mode, present, rng, spd, energy):
        with self._lock:
            self._data = C4001Data(mode, present, rng, spd, energy,
                                   self._mode_since, time.time())

    # ── UART ──────────────────────────────────────────────────────
    def _init_uart(self) -> bool:
        port, baud = self.cfg.c4001_port, self.cfg.c4001_baud
        try:
            self._port = _open_serial(port, baud)
        except (serial.SerialException, OSError) as e:
            logger.error(f"[C4001] Serial error on {port}: {e} "
                         f"(dtoverlay=uart5 in config.txt? see sensors/c4001_radar.py)")
            return False
        self._mode = None
        self._start(self._uart_loop)
        logger.info(f"[C4001] Presence radar on {port} @ {baud}")
        return True

    def _uart_send(self, cmds, term: str):
        for c in cmds:
            self._port.write((c + term).encode("ascii"))
            time.sleep(0.1)

    def _uart_loop(self):
        buf = b""
        attempts = 0                       # mode-change tries for the current request
        last_line = time.monotonic()
        last_kick = last_line
        while self._running:
            try:
                chunk = self._port.read(self._port.in_waiting or 1)
            except (serial.SerialException, OSError) as e:
                logger.error(f"[C4001] Read error: {e}")
                self._online = False
                break
            now_m = time.monotonic()
            if chunk:
                buf += chunk
                *lines, buf = buf.split(b"\n")
                if len(buf) > 512:         # garbage without newlines (wrong baud)
                    buf = b""
                for raw in lines:
                    r = parse_uart_line(raw.decode("ascii", "replace"))
                    if r is None:
                        continue
                    last_line = now_m
                    mode = r[0]
                    if mode != self._mode:
                        logger.info(f"[C4001] Mode {MODE_NAMES[mode]}")
                        self._mode, self._mode_since = mode, time.time()
                    self._publish(*r)
            try:
                if self._mode is not None and self._mode != self._wanted:
                    if now_m >= self._next_switch:
                        # DFRobot's library sends the commands with no line ending; if the
                        # sensor ignores that, the retry adds CR LF.
                        term = "" if attempts % 2 == 0 else "\r\n"
                        if attempts:
                            logger.warning(f"[C4001] Mode change to "
                                           f"{MODE_NAMES[self._wanted]} not seen — retry {attempts}")
                        self._uart_send(("sensorStop", f"setRunApp {self._wanted}",
                                         "saveConfig", "sensorStart"), term)
                        attempts += 1
                        self._next_switch = time.monotonic() + _UART_RETRY_S
                else:
                    attempts = 0
                if now_m - last_line > _UART_SILENT_S and now_m - last_kick > _UART_SILENT_S:
                    last_kick = now_m
                    logger.warning(f"[C4001] No output for {now_m - last_line:.0f}s — sending "
                                   f"sensorStart (check TX/RX crossed, board switch on UART, "
                                   f"{self.cfg.c4001_baud} baud)")
                    self._uart_send(("sensorStart",), "")
                    self._uart_send(("sensorStart",), "\r\n")
            except (serial.SerialException, OSError) as e:
                logger.error(f"[C4001] Write error: {e}")
                self._online = False
                break

    # ── I2C ───────────────────────────────────────────────────────
    def _init_i2c(self) -> bool:
        try:
            self._bus = _open_bus(self.cfg.c4001_i2c_bus)
            running, mode, _ = parse_status(self._read(REG_STATUS, 1)[0])
            if not running:
                self._write(REG_CTRL0, CMD_START)
                time.sleep(0.2)
            self._mode = self._wanted = mode
        except Exception as e:     # no smbus module, no device (OSError: Remote I/O)
            logger.error(f"[C4001] Not found on I2C-{self.cfg.c4001_i2c_bus} "
                         f"0x{self.addr:02X}: {e}")
            self._close()
            return False
        self._mode_since = time.time()
        self._start(self._poll_loop)
        logger.info(f"[C4001] Presence radar online on I2C-{self.cfg.c4001_i2c_bus} "
                    f"0x{self.addr:02X}, mode {MODE_NAMES[self._mode]}")
        return True

    def _read(self, reg: int, n: int):
        return self._bus.read_i2c_block_data(self.addr, reg, n)

    def _write(self, reg: int, value: int):
        self._bus.write_i2c_block_data(self.addr, reg, [value])

    def _switch_mode(self):
        """The sensor only offers 'toggle mode': toggle, wait, then confirm from STATUS."""
        want = self._wanted
        self._write(REG_CTRL1, CMD_CHANGE_MODE)
        time.sleep(_MODE_CHANGE_S)
        _, mode, _ = parse_status(self._read(REG_STATUS, 1)[0])
        self._mode = mode
        self._mode_since = time.time()
        if mode == want:
            logger.info(f"[C4001] Mode -> {MODE_NAMES[mode]}")
        else:
            logger.warning(f"[C4001] Mode change to {MODE_NAMES[want]} failed (still "
                           f"{MODE_NAMES[mode]}) — retrying in 5 s")
            self._next_switch = time.monotonic() + 5.0

    def _poll_loop(self):
        period = 1.0 / max(0.5, self.cfg.c4001_poll_hz)
        errors = 0
        while self._running:
            t = time.monotonic()
            try:
                if self._wanted != self._mode and t >= self._next_switch:
                    self._switch_mode()
                self._publish(self._mode, *parse_result(self._mode, self._read(REG_RESULT, 7)))
                errors = 0
            except OSError as e:
                errors += 1
                if errors in (3, 50) or errors % 300 == 0:
                    logger.warning(f"[C4001] I2C read error x{errors}: {e}")
            time.sleep(max(0.0, period - (time.monotonic() - t)))

    # ── Demo ──────────────────────────────────────────────────────
    def _demo_loop(self):
        # Presence that comes and goes every ~20 s, so the HOVER confirm can be watched.
        t0 = time.time()
        while self._running:
            if self._wanted != self._mode:
                time.sleep(_MODE_CHANGE_S)
                self._mode, self._mode_since = self._wanted, time.time()
            present = (time.time() - t0) % 20 < 14
            if self._mode == EXIST_MODE:
                self._publish(EXIST_MODE, present, 0.0, 0.0, 0)
            else:
                self._publish(SPEED_MODE, present, 3.2, 0.4, 900)
            time.sleep(0.2)
