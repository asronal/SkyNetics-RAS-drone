"""
Live network stream of the OSD video (GPU display path, `main.py --stream`).

    VLC on the laptop:  http://<pi-address>:<stream_port>/

How it stays cheap on a busy Pi 4:
  * OsdBurnIn (Picamera2 pre_callback, display process) blends the OSD into the
    camera's own main buffer — only inside the OSD's rectangles (~3 ms). The GL
    display then shows that same buffer, so its separate OSD layer is unused.
  * Picamera2's H264Encoder takes that buffer by dmabuf (no CPU copy; the Pi's
    codec does the RGB->YUV conversion and H.264 in hardware).
  * ffmpeg only wraps the H.264 in MPEG-TS and serves it over HTTP (-c copy).

One viewer at a time. The encoder never blocks: frames go through a small
queue and are dropped while nobody watches; each new viewer starts on a
keyframe (SPS/PPS repeated with every I-frame, one per second).
"""

import logging
import queue
import shutil
import subprocess
import threading
import time
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger("stream")

Rect = Tuple[int, int, int, int]


class OsdBurnIn:
    """CPU copy of the OSD layer (premultiplied RGBA, same byte order as the
    XBGR8888 main stream) copied into each camera frame.

    Write-only on purpose: camera buffers are uncached for the CPU, so reading
    them back for a true alpha blend took ~11 ms a frame (vs ~3 ms on normal
    memory). Pixels at least ~40% opaque are copied, the faint anti-aliasing
    fringe is skipped — the OSD's black text outlines hide the difference."""

    ALPHA_MIN = 100

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.rgba = np.zeros((h, w, 4), np.uint8)
        self.mask = np.zeros((h, w), np.uint8)
        self.regions: List[Rect] = []
        self._ms: List[float] = []

    def apply_blocks(self, blocks):
        for x, y, block in blocks:
            bh, bw = block.shape[:2]
            self.rgba[y:y + bh, x:x + bw] = block
            self.mask[y:y + bh, x:x + bw] = block[..., 3] >= self.ALPHA_MIN

    def set_regions(self, regions: List[Rect]):
        self.regions = regions

    def burn(self, request, MappedArray):
        t0 = time.perf_counter()
        with MappedArray(request, "main") as m:
            a = m.array
            for x0, y0, x1, y1 in list(self.regions):
                cv2.copyTo(self.rgba[y0:y1, x0:x1], self.mask[y0:y1, x0:x1], a[y0:y1, x0:x1])
        self._ms.append((time.perf_counter() - t0) * 1000)

    def pop_ms(self) -> float:
        ms, self._ms = self._ms, []
        return float(np.median(ms)) if ms else 0.0


def _picamera2_output_base():
    from picamera2.outputs import Output
    return Output


class StreamServer:
    """Picamera2 encoder output -> ffmpeg (MPEG-TS over HTTP, one viewer)."""

    def __init__(self, cfg):
        Output = _picamera2_output_base()
        server = self

        class _QueueOutput(Output):
            def outputframe(self, frame, keyframe=True, timestamp=None, packet=None, audio=False):
                server._push(bytes(frame), keyframe)

        self.cfg = cfg
        self.output = _QueueOutput()
        self._q: "queue.Queue" = queue.Queue(maxsize=15)
        self.bitrate = 400_000
        self._need_key = True
        self._stop = threading.Event()
        self._proc = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="stream")
        self.sent = 0
        self.dropped = 0

    def _push(self, data: bytes, keyframe: bool):
        # After a dropped frame the following P-frames can't be decoded (smeared
        # picture until the next I-frame), so skip straight to the next keyframe.
        if self._need_key and not keyframe:
            self.dropped += 1
            return
        try:
            self._q.put_nowait((data, keyframe))
            self._need_key = False
        except queue.Full:
            self.dropped += 1
            self._need_key = True

    def start(self, picam2, fps: float) -> bool:
        if shutil.which("ffmpeg") is None:
            logger.error("[STREAM] ffmpeg not found — streaming disabled")
            return False
        from picamera2.encoders import H264Encoder
        bitrate = int(float(str(self.cfg.stream_bitrate).lower().rstrip("k")) * 1000) \
            if str(self.cfg.stream_bitrate).lower().endswith("k") else int(self.cfg.stream_bitrate)
        # Encode every Nth camera frame: on a slow link fewer frames get more bits each.
        skip = max(1, int(round(fps / max(1.0, float(self.cfg.stream_fps)))))
        self.bitrate = bitrate
        self.encoder = H264Encoder(bitrate=bitrate, repeat=True, iperiod=max(1, int(round(fps / skip))))
        self.encoder.frame_skip_count = skip
        picam2.start_encoder(self.encoder, self.output, name="main")
        self._thread.start()
        logger.info(f"[STREAM] H.264 {bitrate // 1000} kbit/s, {fps / skip:.0f} fps on http://<this-pi>:{self.cfg.stream_port}/ "
                    f"— open it in VLC")
        return True

    def stop(self, picam2):
        self._stop.set()
        try:
            picam2.stop_encoder(self.encoder)
        except Exception as e:
            logger.debug(f"[STREAM] stop_encoder: {e}")
        self._kill()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _kill(self):
        p = self._proc
        if p is not None and p.poll() is None:
            p.kill()

    def _spawn(self):
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-fflags", "nobuffer", "-probesize", "32768", "-analyzeduration", "0",
            "-use_wallclock_as_timestamps", "1", "-f", "h264", "-i", "-",
            "-c:v", "copy", "-f", "mpegts", "-flush_packets", "1", "-muxdelay", "0",
            # Socket buffer of ~0.3 s of video: when the Wi-Fi stalls, frames are
            # dropped here (and the stream resumes on a keyframe) instead of piling
            # up as delay — but big enough for keyframes at full bitrate (a fixed
            # 32 KB halved the frame rate at 2.5 Mbit/s on a fast link).
            "-send_buffer_size", str(max(32768, int(self.bitrate / 8 * 0.3))),
            "-listen", "1", f"http://0.0.0.0:{int(self.cfg.stream_port)}/",
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)

    def _next(self, keyframe_only: bool):
        while not self._stop.is_set():
            try:
                data, key = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if key or not keyframe_only:
                return data
        return None

    def _flush(self):
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def _run(self):
        while not self._stop.is_set():
            self._proc = self._spawn()
            t_start, n, waiting = time.time(), 0, True
            try:
                data = self._next(keyframe_only=True)
                while data is not None and self._proc.poll() is None:
                    t0 = time.perf_counter()
                    self._proc.stdin.write(data)     # blocks while ffmpeg waits for a viewer
                    self._proc.stdin.flush()
                    n += 1
                    self.sent += 1
                    if time.perf_counter() - t0 > 0.5:
                        # A viewer just connected after a wait: drop the backlog and
                        # restart from a fresh keyframe so the picture is live.
                        if waiting:
                            logger.info("[STREAM] Viewer connected")
                            waiting = False
                        self._flush()
                        data = self._next(keyframe_only=True)
                        continue
                    data = self._next(keyframe_only=False)
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                self._kill()
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
                self._proc.wait(timeout=2.0)
            if self._stop.is_set():
                break
            if n < 3 and time.time() - t_start < 2.0:
                logger.warning(f"[STREAM] ffmpeg exited (code {self._proc.returncode}) — retrying in 5 s")
                self._stop.wait(5.0)
            else:
                logger.info("[STREAM] Viewer disconnected — waiting for the next one")
                self._flush()
