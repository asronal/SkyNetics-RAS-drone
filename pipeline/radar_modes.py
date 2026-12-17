"""
Flight state (from FC telemetry) and which radar readings to trust in it.

mmWave presence radars assume the sensor itself is still: while the drone moves, the
ground, its own motion and vibration show up as targets. So radar is only used when the
platform is still — on the ground, or in a steady hover — and the C4001's mode follows:

  state    how it is detected                         radar in fusion  C4001 mode
  GROUND   FC disarmed                                yes              EXIST
  HOVER    armed, level, not climbing, low rotation,  yes              EXIST
           above hover_min_alt_m, for hover_settle_s
  FLIGHT   armed, anything else                       no               SPEED (OSD info)
  NO FC    no FC link                                 radar_trust_without_fc  EXIST/SPEED

GPS is off on this drone, so horizontal drift can't be measured: a level attitude and low
rotation rates stand in for "holding position" (in ANGLE mode, tilt = horizontal
acceleration). With a GPS fix (>= 6 sats) the ground speed is checked too.

"Still person": the C4001 (EXIST mode) reports presence continuously for still_confirm_s,
counted only after it has settled in this mode and state (c4001_settle_s — presence it
picked up while the drone was still moving is held for a few seconds), and the LD2450
sees nobody moving. A person moving is reported by the LD2450 straight away.
"""

import time
from dataclasses import dataclass
from typing import Optional

from sensors.c4001_radar import C4001Data, EXIST_MODE, SPEED_MODE
from sensors.ld2450_radar import PresenceData

GROUND, FLIGHT, HOVER, NO_FC = "GROUND", "FLIGHT", "HOVER", "NO FC"

_EXIT_MARGIN = 1.5     # leave HOVER only when a limit is exceeded by 50% (no flicker)
_GPS_MIN_SATS = 6
_MOVING_CM_S = 10      # LD2450 target speed that counts as moving (as ld2450_radar.py)
_PRESENCE_GAP_S = 1.0  # a C4001 dropout shorter than this doesn't restart the count
_MOVING_HOLD_S = 2.0   # LD2450 targets flicker frame to frame: "moving" lasts this long


class FlightStateMonitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state = NO_FC
        self.since = time.time()
        self._calm_since: Optional[float] = None

    def _calm(self, t: dict, margin: float) -> bool:
        c = self.cfg
        rate = max(abs(t.get("roll_rate", 0.0)), abs(t.get("pitch_rate", 0.0)),
                   abs(t.get("yaw_rate", 0.0)))
        ok = (c.hover_min_alt_m <= 0 or t.get("alt_m", 0.0) >= c.hover_min_alt_m)
        ok = (ok
              and abs(t.get("climb_ms", 0.0)) <= c.hover_max_climb_ms * margin
              and abs(t.get("roll", 0.0)) <= c.hover_max_tilt_deg * margin
              and abs(t.get("pitch", 0.0)) <= c.hover_max_tilt_deg * margin
              and rate <= c.hover_max_rate_dps * margin)
        if ok and t.get("sats", 0) >= _GPS_MIN_SATS:
            ok = t.get("speed_kmh", 0.0) <= c.hover_max_speed_kmh * margin
        return ok

    def update(self, telem: dict, fc_online: bool, now: Optional[float] = None) -> str:
        now = time.time() if now is None else now
        calm_since, self._calm_since = self._calm_since, None
        if not fc_online:
            new = NO_FC
        elif not telem.get("armed", False):
            new = GROUND
        elif self.state == HOVER:
            # Wider limits to stay in HOVER; leaving it restarts the settle count.
            new = HOVER if self._calm(telem, _EXIT_MARGIN) else FLIGHT
        elif self._calm(telem, 1.0):
            self._calm_since = now if calm_since is None else calm_since
            new = HOVER if now - self._calm_since >= self.cfg.hover_settle_s else FLIGHT
        else:
            new = FLIGHT
        if new != self.state:
            self.state, self.since = new, now
        return self.state


@dataclass
class RadarVerdict:
    state: str = NO_FC
    trusted: bool = False        # radar readings may feed fusion / alerts
    c4001_mode: int = SPEED_MODE
    moving_person: bool = False  # LD2450: someone moving
    still_person: bool = False   # C4001: presence held still_confirm_s, nobody moving
    still_s: float = 0.0         # seconds of continuous C4001 presence counted so far


class RadarArbiter:
    def __init__(self, cfg):
        self.cfg = cfg
        self.flight = FlightStateMonitor(cfg)
        self._trusted_since: Optional[float] = None
        self._still_start: Optional[float] = None
        self._last_present = 0.0
        self._last_moving = -1e9

    def update(self, telem: dict, fc_online: bool, ld: Optional[PresenceData],
               c4: Optional[C4001Data], now: Optional[float] = None) -> RadarVerdict:
        now = time.time() if now is None else now
        c = self.cfg
        state = self.flight.update(telem, fc_online, now)
        trusted = state in (GROUND, HOVER) or (state == NO_FC and c.radar_trust_without_fc)
        if not trusted:
            self._trusted_since = None
        elif self._trusted_since is None:
            self._trusted_since = now

        if not trusted:
            self._last_moving = -1e9
        elif ld is not None and any(abs(t.speed_cm_s) >= _MOVING_CM_S for t in ld.targets):
            self._last_moving = now
        moving = trusted and now - self._last_moving <= _MOVING_HOLD_S

        still_s = 0.0
        settled = (trusted and c4 is not None and c4.mode == EXIST_MODE
                   and now - max(c4.mode_since, self._trusted_since) >= c.c4001_settle_s)
        if settled and c4.present:
            self._last_present = now
            if self._still_start is None:
                self._still_start = now
        elif not settled or now - self._last_present > _PRESENCE_GAP_S:
            self._still_start = None
        if self._still_start is not None:
            still_s = now - self._still_start

        return RadarVerdict(
            state=state,
            trusted=trusted,
            c4001_mode=EXIST_MODE if trusted else SPEED_MODE,
            moving_person=moving,
            still_person=still_s >= c.still_confirm_s and not moving,
            still_s=still_s,
        )
