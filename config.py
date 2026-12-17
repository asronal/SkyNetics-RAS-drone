"""
Rescue Drone v3 — System Configuration
Hardware: BotWing F722 | MLX90640 | RPi Cam Module 3 | HLK-LD2450
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

# Anchor every relative output path (logs, snapshots, models, config) to
# THIS file's own directory instead of the process's current working
# directory. Bare relative paths like "output/" or "rescue.log" resolve
# against whatever's CWD when the script is launched — cd into the repo
# and it's fine, but launch via an absolute path from $HOME, a systemd
# WorkingDirectory that doesn't match the actual clone location, or a cron
# job, and everything scatters into that directory instead of the repo.
BASE_DIR = Path(__file__).resolve().parent


@dataclass
class Config:

    # ── MLX90640 Thermal Camera (I2C) ─────────────────────────────
    # 32×24 pixels, 55° FOV, I2C address 0x33
    # Wiring: SDA→Pin3, SCL→Pin5, VCC→3.3V(Pin1), GND→Pin6
    # Sensor refresh rate in Hz (1/2/4/8/16; a full frame = 2 subpages, so 4 Hz
    # gives ~2 frames/s). 8 Hz needs dtparam=i2c_arm_baudrate=400000 in
    # config.txt: at the default 100 kHz every 8 Hz read fails. At 400 kHz, 8 Hz vs 4 Hz
    # (2026-10-30): 3.9 vs 2.0 frames/s, 0 errors, pixel noise 0.18 vs 0.13 C, whole app
    # 40% vs 37% CPU — headroom left for AnyDesk / the network.
    thermal_fps: int = 8
    thermal_min_temp: float = -20.0   # °C cold snow background
    thermal_max_temp: float = 40.0    # °C human body ~37°C
    thermal_colormap: str = "inferno"
    # Remove the MLX90640's subpage checkerboard and frame-to-frame level flicker
    # (sensors/thermal_camera.py _denoise). Absolute °C stay as the sensor reports.
    thermal_denoise: bool = True

    # ── RPi Camera Module 3 (CSI / libcamera) ─────────────────────
    # Sony IMX708, 12MP — captured at 640×360 for display
    # 16:9 to match display_width/display_height (and the IMX708's native
    # 2304x1296 full-frame readout) — keeps the RGB resize in rescue_display
    # a uniform scale instead of stretching a 4:3 capture into a 16:9 canvas.
    # Uses libcamera backend (NOT cv2.VideoCapture)
    # Wiring: Connect ribbon cable to Raspberry Pi 4's primary CSI camera port. Silver contacts facing HDMI ports.
    rgb_width: int = 640
    rgb_height: int = 360
    rgb_fps: int = 30
    # Continuous autofocus (PDAF). False = fixed focus at ~2 m (sensors/rgb_camera.py
    # _LENS_POSITION) with the AF algorithm disabled. PDAF needs a healthy camera ribbon:
    # a damaged one corrupts the focus data ("PDAF data in unsupported format").
    camera_autofocus: bool = True
    # Camera mounted upside down: rotate the image 180 deg (done by the sensor's own
    # flip, no CPU cost; YOLO, OSD, snapshots, recording and --stream all see it upright).
    camera_rotate_180: bool = True

    # ── HLK-LD2450 2D Tracking Radar (UART) ──────────────────────
    # 24GHz FMCW — up to 3 targets with X/Y position + speed, ~6 m
    # (settings keep their old ld2410_* names so existing configs still work)
    # Does NOT produce point cloud or Doppler velocity
    # Wiring: TX→RPi RX(GPIO15/Pin10), RX→RPi TX(GPIO14/Pin8), VCC→5V, GND→GND
    ld2410_port: str = "/dev/ttyAMA0"   # RPi UART0 (disable BT first)
    ld2410_baud: int = 256000           # LD2450 default baud
    ld2410_max_range_cm: int = 600      # LD2450 rated range is 6 m (radar scope scale)

    # ── DFRobot C4001 24GHz presence radar (UART) ────────────────
    # Confirms a person who is NOT moving (casualty) during a steady hover; the LD2450
    # only tracks people who move. sensors/c4001_radar.py, pipeline/radar_modes.py.
    # Wiring (UART5): D/T→GPIO13 Pin33 (RX), C/R→GPIO12 Pin32 (TX), +→3.3V Pin17 (not 5V:
    # its TX would drive 5V into the Pi), −→GND Pin34; board switch on UART;
    # dtoverlay=uart5 in /boot/firmware/config.txt + reboot. I2C option: see the driver.
    # Point it straight down; mount on foam, away from the props.
    c4001_enabled: bool = True
    c4001_interface: str = "uart"       # "uart" or "i2c"
    c4001_port: str = "/dev/ttyAMA5"    # dtoverlay=uart5 -> ttyAMA5 (check: ls /dev/ttyAMA*)
    c4001_baud: int = 9600              # C4001 UART default
    c4001_i2c_bus: int = 1
    c4001_i2c_addr: int = 0x2A          # 0x2A default, 0x2B with the address switch
    c4001_poll_hz: float = 5.0          # I2C only (UART: the sensor sends on its own)
    # Presence seen while the drone was still moving is held by the sensor for a few
    # seconds — ignore readings for this long after entering HOVER / EXIST mode.
    c4001_settle_s: float = 3.0
    # Continuous C4001 presence (and nobody moving on the LD2450) for this long during a
    # hover = "POSSIBLE CASUALTY" on the OSD.
    still_confirm_s: float = 8.0

    # ── Hover detection (FC telemetry) → radar modes ─────────────
    # Radar is trusted only while the drone is still: disarmed, or HOVER = armed and all
    # limits below held for hover_settle_s. GPS is off, so level attitude + low rotation
    # rates stand in for "holding position" (ground speed is checked only with a GPS fix).
    hover_settle_s: float = 2.0
    hover_max_tilt_deg: float = 5.0     # |roll| and |pitch|
    hover_max_climb_ms: float = 0.3     # |vertical speed|
    hover_max_rate_dps: float = 15.0    # roll / pitch / yaw rotation rate
    hover_max_speed_kmh: float = 3.0    # only with a GPS fix
    hover_min_alt_m: float = 0.5        # FC altitude above arming point; 0 = don't check
    # No FC link: trust radar (bench tests on a tripod). Set False to ignore radar then.
    radar_trust_without_fc: bool = True

    # ── BotWing F722 Flight Controller (MAVLink) ──────────────────
    # Sends detection alerts to FC → triggers LED/buzzer on drone
    # MAVLink uses a second hardware UART on the Pi 4.
    # Wiring: F722 TX → RPi RX (e.g., GPIO1 / Pin 28 for UART2), F722 RX → RPi TX (e.g., GPIO0 / Pin 27 for UART2), GND → RPi GND
    fc_enabled: bool = True             # FC UART3 <-> Pi UART2 (pins 27/28), 2026-11-28
    fc_port: str = "/dev/ttyAMA2"       # dtoverlay=uart2 -> ttyAMA2
    fc_baud: int = 115200              # INAV MAVLink default baud
    fc_heartbeat_interval_sec: float = 5.0  # reconnect retry interval on UART error
    # LiPo cells for the OSD CELL voltage: 0 = auto-detect from the pack voltage
    # (works for the 3S test pack and the 6S flight pack); set e.g. 6 to force it.
    battery_cells: int = 0

    # ── ML: YOLO11n ONNX (aerial person detector, 2026-10-24) ─────
    # Trained on VisDrone + HERIDAL + COCO (model_handoff/Handoff_results.md).
    # Previous YOLOv8n@320 model kept as models/rgb_human_old_v8n320.onnx.
    yolo_model_path: str = str(BASE_DIR / "models" / "rgb_human.onnx")
    # int = square, or (width, height) for a rectangular export, e.g. (512, 288).
    # The ONNX file's own input shape overrides this when they differ.
    yolo_input_size: Union[int, Tuple[int, int]] = 416
    # RPi4 has 4 cores total. Letting ONNX Runtime's thread pool claim all 4
    # during every YOLO call starves the camera/display/sensor threads of
    # CPU for that ~200ms window, which shows up as video stutter in sync
    # with inference even though the threads are architecturally decoupled.
    # Leave at least one core free for everything else.
    # Measured on the Pi 4 with the full pipeline running: detection rate is
    # set by the ~0.5s MLX90640 read, not YOLO — 1 thread gave the same
    # 1.06 inference fps as 2 threads (1.08) while the 30fps display loop
    # went from 19.4fps to 23.1fps (worst frame gap 299ms -> 140ms).
    yolo_intra_threads: int = 1
    # 0.35 was chosen for the old model (its top false positive on VisDrone
    # scored 0.32). The aerial model at 0.25: +22% aerial recall (VisDrone
    # R 0.319 / P 0.661), dark-frame false alarms unchanged (1 in 300 frames),
    # F1 within 0.01 of its best. Lower than 0.20 doubles false positives.
    yolo_conf_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45
    # YOLO about once a second, whatever the thermal rate. The 416 px model (~358 ms
    # int8) on every cycle (~1.9/s) gave 45-57 display gaps >50 ms per 30 s and +6 ms
    # latency; ~1/s gives 7 gaps, 0 skipped frames (bench_gpu, 2026-10-24) and
    # leaves CPU for AnyDesk / the network.
    yolo_interval_s: float = 1.0
    # Preprocessing must match how rgb_human.onnx was actually trained/exported.
    # True (default) = letterbox (pad to preserve aspect ratio) — correct if
    # trained via the standard Ultralytics dataloader.
    # False = plain stretch-resize straight to yolo_input_size, no padding —
    # try this if boxes are consistently offset (usually vertically, on a
    # 16:9 camera feed) under letterbox mode; that symptom matches a model
    # trained with a plain resize instead of letterboxing.
    yolo_letterbox: bool = True
    # Use <model>_int8.onnx (made by tools/quantize_yolo.py) when it exists and
    # is not older than the float model: 251ms vs 292ms per frame on the Pi 4
    # with the same accuracy (coco128 held-out people). Older = stale after a
    # retrain, so the float model is used instead (with a warning).
    yolo_int8: bool = True

    # ── ML: Anomaly Detector ─────────────────────────────────────
    anomaly_enabled: bool = True
    anomaly_min_area_px: int = 150
    anomaly_min_conf: float = 0.30

    # ── Sensor Fusion weights ────────────────────────────────────
    weight_thermal: float = 0.65        # thermal is primary
    weight_radar: float = 0.25          # LD2450 presence confirmation
    weight_anomaly: float = 0.10
    fusion_iou_merge: float = 0.30

    # ── SORT Tracker ─────────────────────────────────────────────
    # Inference is gated by the MLX90640 (one frame per ~520ms at REFRESH_4_HZ),
    # so the pipeline runs at ~1.9 cycles/s, not 4 — ages are counted in cycles.
    # 6 cycles ≈ 3s before a lost track's box disappears.
    tracker_max_age: int = 6
    tracker_min_hits: int = 1
    tracker_iou_thresh: float = 0.25

    # ── Display (VTX Composite Out) ──────────────────────────────
    # Outputting to an analog VTX uses the Pi 4's composite 3.5mm TRRS jack or test pads.
    # Wiring (TRRS Jack): Tip=Audio L, Ring1=Audio R, Ring2=GND, Sleeve=Composite Video.
    # Connect Sleeve to VTX Video-IN, and Ring2 to VTX GND.
    # Enable with 'dtoverlay=vc4-kms-v3d,composite' in /boot/firmware/config.txt (turns HDMI off
    # on a Pi 4) and 'vc4.tv_norm=PAL' or NTSC in cmdline.txt. ('enable_tvout' / 'sdtv_mode' are
    # legacy-firmware settings and have no effect under the KMS driver.)
    display_width: int = 1280
    display_height: int = 720
    fullscreen: bool = True             # Maximize window for composite VTX output
    # "auto": "composite" when the Pi's composite output is active, else "hdmi".
    # "composite" (display/screen.py apply_display_profile) switches to the
    # output's own resolution (720x576 PAL / 720x480 NTSC), 4:3 camera streams
    # (the camera's 16:9 picture is centre-cropped, which also gives PAL's
    # pixel shape exactly), the output's frame rate and the composite OSD style.
    display_profile: str = "auto"
    osd_style: str = "hdmi"             # set by the display profile
    # "gpu": camera video composited by the GPU straight from the camera's
    #        buffers (every camera frame, zero-copy), OSD as a separate layer —
    #        needs a desktop (X11) session. Measured fullscreen on 1080p HDMI
    #        with the full ML pipeline: 30.0fps with 0 frames skipped and ~3
    #        gaps >50ms per 30s at 43% total CPU, vs "opencv" 27fps with ~63
    #        gaps >50ms at 64% CPU.
    # "opencv": OSD drawn into each frame and shown in a cv2 window.
    # "auto": gpu when available, otherwise opencv (always opencv in demo mode).
    display_backend: str = "auto"
    headless: bool = False
    record: bool = False
    # Live H.264 stream of the OSD video (main.py --stream, GPU display only):
    # Pi hardware encoder, MPEG-TS over HTTP — open http://<pi>:<port>/ in VLC.
    stream_enabled: bool = False
    stream_port: int = 5600
    # The drone's Wi-Fi measured only ~0.5 Mbit/s Pi->laptop (2026-11-28): 400k
    # arrives at the full 30 fps; 2500k managed ~8 fps. Raise it on Ethernet / 5 GHz.
    stream_bitrate: str = "400k"
    stream_fps: float = 15              # encode every 2nd frame at 30 fps: sharper on slow Wi-Fi
    output_video: str = str(BASE_DIR / "output" / "recording.mp4")

    # ── Alerts & Snapshots ───────────────────────────────────────
    alert_cooldown_sec: float = 4.0
    snapshot_enabled: bool = True
    snapshot_dir: str = str(BASE_DIR / "output")
    snapshot_cooldown: float = 5.0

    # ── Misc ─────────────────────────────────────────────────────
    demo_mode: bool = False

    def __post_init__(self):
        (BASE_DIR / "output").mkdir(exist_ok=True)
        Path(self.snapshot_dir).mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "models").mkdir(exist_ok=True)
        (BASE_DIR / "config").mkdir(exist_ok=True)
