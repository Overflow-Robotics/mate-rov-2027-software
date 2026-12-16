import re
import socket
import threading
import time
import paramiko

DEFAULT_START_CMD = "bash ~/start_all.sh"

DEFAULT_STOP_CMD = "pkill -INT -f '([s]tart_all.sh|[u]streamer|[f]fmpeg)' 2>/dev/null || true"

DEFAULT_TEMPS_CMD = (
    "for z in /sys/class/thermal/thermal_zone*; do "
    '[ -r "$z/temp" ] && [ -r "$z/type" ] || continue; '
    't=$(tr -d "\\r\\n" < "$z/type" 2>/dev/null); '
    'v=$(tr -d "\\r\\n" < "$z/temp" 2>/dev/null); '
    'case "$v" in ""|*[^0-9-]*) continue ;; esac; '
    'printf "%s=%s\\n" "$t" "$v"; '
    "done"
)

DEFAULT_FAN_AUTO_CMD = (
    "for m in /sys/class/hwmon/hwmon*/pwm1_enable; do "
    '[ -w "$m" ] && echo 2 > "$m" 2>/dev/null || true; '
    "done; "
    "systemctl start nvfancontrol >/dev/null 2>&1 || true; "
    'echo "Fan mode: Automatic"'
)

DEFAULT_FAN_MAX_CMD = (
    "systemctl stop nvfancontrol >/dev/null 2>&1 || true; "
    "jetson_clocks --fan >/dev/null 2>&1 || true; "
    "for p in /sys/class/hwmon/hwmon*/pwm1 /sys/devices/pwm-fan/target_pwm; do "
    '[ -w "$p" ] && echo 255 > "$p" 2>/dev/null || true; '
    "done; "
    'echo "Fan mode: Maximum (100%)"'
)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
PROMPT_RE = re.compile(r"^[^@\s]+@[^:\s]+:[^$#]*[$#]\s*$")
NOISE_PATTERNS = (
    re.compile(r"^frame=\s*\d+.*fps="),
    re.compile(r"^--\s+(INFO|WARN|ERROR|DEBUG)\s+\["),
    re.compile(r"^=+$"),
    re.compile(r"^Sleeping \d+ seconds before new stream init"),
)


def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class Jetson:
    """SSH controller for the Jetson Nano used by app.py."""

    def __init__(self, cfg: dict, log):
        self.cfg = dict(cfg)
        self.log = log

        self.host = self.cfg.get("host", "192.168.137.132")
        self.port = int(self.cfg.get("port", 22))
        self.user = self.cfg.get("user", "jet")
        self.password = self.cfg.get("password", "jet")
        self.key_file = self.cfg.get("key_file", "")

        self.start_cmd = (self.cfg.get("start_cmd") or "").strip() or DEFAULT_START_CMD
        self.stop_cmd = (self.cfg.get("stop_cmd") or "").strip() or DEFAULT_STOP_CMD
        self.check_cmd = (self.cfg.get("check_cmd") or "").strip()
        self.temps_cmd = (self.cfg.get("temps_cmd") or "").strip() or DEFAULT_TEMPS_CMD
        self.fan_auto_cmd = (self.cfg.get("fan_auto_cmd") or "").strip() or DEFAULT_FAN_AUTO_CMD
        self.fan_max_cmd = (self.cfg.get("fan_max_cmd") or "").strip() or DEFAULT_FAN_MAX_CMD

        self.camera_ports = list(self.cfg.get("camera_ports") or [8081, 8082, 8083, 8084])
        raw_path = (self.cfg.get("camera_stream_path") or "/stream").strip()
        self.camera_stream_path = raw_path if raw_path.startswith("/") else "/" + raw_path

        self.auto_connect = bool(self.cfg.get("auto_connect", True))
        self.auto_start_cameras = bool(self.cfg.get("auto_start_cameras", True))
        self.auto_retry_s = float(self.cfg.get("auto_retry_s", 3))
        self.poll_s = float(self.cfg.get("poll_s", 1.5))
        self.connect_timeout_s = float(self.cfg.get("connect_timeout_s", 6))

        self._lock = threading.Lock()
        self._stop_all = threading.Event()
        self._stop_reader = threading.Event()

        self._client = None
        self._shell = None

        self._ssh_state = "disconnected"   # disconnected | connecting | connected | failed
        self._cam_state = "unknown"        # unknown | stopped | starting | running | stopping | failed
        self._fan_mode = "auto"            # auto | maximum | setting_auto | setting_maximum | failed_auto | failed_maximum
        self._cpu_temp_c = None
        self._gpu_temp_c = None

        self._manual_disconnect = False
        self._manual_cam_stop = False
        self._connect_gen = 0              # bumped on every connect/disconnect, so a finished attempt can detect it was cancelled
        self._auto_started_once = False
        self._last_start_ts = 0.0
        self._last_stop_ts = 0.0
        self._last_log_msg = ""
        self._last_log_ts = 0.0
        self._shell_line_buf = ""

        self._auto_thread = None
        self._poll_thread = None

    def _emit(self, msg: str, dedup_s: float = 2.0):
        msg = (msg or "").strip()
        if not msg:
            return
        now = time.monotonic()
        with self._lock:
            if msg == self._last_log_msg and (now - self._last_log_ts) < dedup_s:
                return
            self._last_log_msg = msg
            self._last_log_ts = now
        self.log.add(msg)

    # ------------------------------------------------------------------
    # Lifecycle & State Queries (called by app.py)
    # ------------------------------------------------------------------
    def start_auto_connect(self):
        self._stop_all.clear()
        if self._auto_thread is None or not self._auto_thread.is_alive():
            self._auto_thread = threading.Thread(target=self._auto_loop, name="jetson-auto", daemon=True)
            self._auto_thread.start()
        if self._poll_thread is None or not self._poll_thread.is_alive():
            self._poll_thread = threading.Thread(target=self._poll_loop, name="jetson-poll", daemon=True)
            self._poll_thread.start()

    def stop_auto_connect(self):
        self._stop_all.set()

    def state(self):
        with self._lock:
            return (
                {
                    "ssh": self._ssh_state,
                    "cameras": self._cam_state,
                    "fan_mode": self._fan_mode,
                },
                self._cpu_temp_c,
                self._gpu_temp_c,
            )

    def camera_urls(self):
        return [
            f"http://{self.host}:{int(p)}{self.camera_stream_path}"
            for p in self.camera_ports
        ]

    # ------------------------------------------------------------------
    # SSH Connect / Disconnect
    # ------------------------------------------------------------------
    def connect(self) -> bool:
        """Always start a fresh connection attempt, whatever the current state is."""
        with self._lock:
            self._manual_disconnect = False
            self._connect_gen += 1                     # any old attempt is cancelled by this new one
            gen = self._connect_gen
            self._ssh_state = "connecting"
            self._cam_state = "unknown"
        self._close_ssh_quietly()                      # drop a previous session while we try again
        self._emit(f"Connecting to Jetson ({self.host})...")
        threading.Thread(target=self._connect_worker, args=(gen,), name="jetson-connect", daemon=True).start()
        return True

    def disconnect(self, manual: bool = True) -> bool:
        """Always disconnect and cancel any connection attempt still in flight."""
        with self._lock:
            if manual:
                self._manual_disconnect = True
            self._connect_gen += 1                 # a still-running attempt sees this and gives up
            was_connected = self._ssh_state == "connected"
            self._ssh_state = "disconnected"
            self._cam_state = "unknown"
            self._cpu_temp_c = None
            self._gpu_temp_c = None
            self._auto_started_once = False
        self._close_ssh_quietly()
        if manual:
            self._emit("Disconnected from Jetson" if was_connected else "Connection attempt cancelled")
        return True

    def _close_ssh_quietly(self):
        self._stop_reader.set()
        with self._lock:
            shell, self._shell = self._shell, None
            client, self._client = self._client, None
            self._shell_line_buf = ""
        if shell is not None:
            try:
                shell.close()
            except Exception:
                pass
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def _connect_worker(self, gen: int):
        """gen = the connect attempt this worker belongs to; a newer connect/disconnect cancels it."""
        self._close_ssh_quietly()
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        try:
            kwargs = {
                "hostname": self.host,
                "port": self.port,
                "username": self.user,
                "timeout": self.connect_timeout_s,
            }
            if self.key_file:
                kwargs["key_filename"] = self.key_file
                if self.password:
                    kwargs["passphrase"] = self.password
            else:
                kwargs["password"] = self.password

            client.connect(**kwargs)
            with self._lock:
                cancelled = gen != self._connect_gen or self._manual_disconnect
            if cancelled:
                client.close()
                self._emit("Connection attempt cancelled", dedup_s=5.0)
                return
            shell = client.invoke_shell(term="xterm", width=120, height=32)
            shell.settimeout(0.2)

            self._stop_reader.clear()
            with self._lock:
                if self._manual_disconnect or self._stop_all.is_set():
                    self._ssh_state = "disconnected"
                    client.close()
                    return
                self._client = client
                self._shell = shell
                self._ssh_state = "connected"
                self._cam_state = "unknown"

            threading.Thread(target=self._shell_reader_loop, name="jetson-shell", daemon=True).start()
            self._emit(f"Connected to Jetson ({self.host})")
            self._read_temperatures_once()

            running = self._check_cameras_running()
            with self._lock:
                if running is True:
                    self._cam_state = "running"
                elif running is False:
                    self._cam_state = "stopped"

                should_start = (
                    self.auto_start_cameras
                    and not self._manual_cam_stop
                    and not self._auto_started_once
                    and running is not True
                )
                if should_start:
                    self._auto_started_once = True

            if should_start:
                time.sleep(0.3)
                self.start_cameras()
        except Exception as exc:
            self._close_ssh_quietly()
            with self._lock:
                if gen != self._connect_gen:                     # a newer attempt owns the state now
                    return
                if self._ssh_state != "disconnected":
                    self._ssh_state = "failed"
                self._cam_state = "unknown"
            self._emit(f"Jetson SSH failed: {exc}", dedup_s=5.0)

    def _shell_reader_loop(self):
        while not self._stop_reader.is_set() and not self._stop_all.is_set():
            with self._lock:
                shell = self._shell
            if shell is None:
                break
            try:
                if shell.recv_ready():
                    raw = shell.recv(4096).decode("utf-8", errors="replace")
                    if raw:
                        clean = ANSI_ESCAPE_RE.sub("", raw).replace("\r\n", "\n").replace("\r", "\n")
                        if "[sudo] password for" in clean.lower():
                            try:
                                shell.send(self.password + "\n")
                            except Exception:
                                pass
                        self._consume_shell_output(clean)
                else:
                    time.sleep(0.05)
            except Exception:
                if not self._stop_reader.is_set() and not self._stop_all.is_set():
                    self._handle_ssh_drop("Jetson SSH connection lost")
                break

    def _is_noisy_line(self, line: str) -> bool:
        if not line or PROMPT_RE.match(line):
            return True
        if line.startswith(self.start_cmd) or (self.stop_cmd and line.startswith(self.stop_cmd)):
            return True
        if "[sudo] password" in line.lower():
            return True
        return any(rx.match(line) for rx in NOISE_PATTERNS)

    def _consume_shell_output(self, text: str):
        self._shell_line_buf += text
        while "\n" in self._shell_line_buf:
            line, self._shell_line_buf = self._shell_line_buf.split("\n", 1)
            line = line.strip()
            if not self._is_noisy_line(line):
                self._emit(line, dedup_s=4.0)

    def _handle_ssh_drop(self, reason: str):
        self._close_ssh_quietly()
        with self._lock:
            if self._ssh_state != "disconnected":
                self._ssh_state = "failed"
            self._cam_state = "unknown"
            self._cpu_temp_c = None
            self._gpu_temp_c = None
            self._auto_started_once = False
        self._emit(reason, dedup_s=3.0)

    # ------------------------------------------------------------------
    # Camera Start / Stop
    # ------------------------------------------------------------------
    def start_cameras(self) -> bool:
        with self._lock:
            if self._ssh_state != "connected" or self._shell is None:
                return False
            if self._cam_state in ("running", "starting"):
                return False
            self._cam_state = "starting"
            self._manual_cam_stop = False
            self._last_start_ts = time.monotonic()
            shell = self._shell

        try:
            self._emit("Starting cameras...")
            shell.send(self.start_cmd + "\n")
            threading.Thread(target=self._wait_cameras_up, name="jetson-cam-up", daemon=True).start()
            return True
        except Exception as exc:
            with self._lock:
                self._cam_state = "failed"
            self._emit(f"Failed to start cameras: {exc}")
            self._handle_ssh_drop("Lost SSH while starting cameras")
            return False

    def _wait_cameras_up(self):
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not self._stop_all.is_set():
            time.sleep(0.5)
            with self._lock:
                if self._ssh_state != "connected" or self._cam_state != "starting":
                    return
            if self._check_cameras_running() is True:
                with self._lock:
                    if self._ssh_state == "connected":
                        self._cam_state = "running"
                self._emit("Cameras running")
                return

    def stop_cameras(self) -> bool:
        with self._lock:
            if self._ssh_state != "connected" or self._shell is None:
                return False
            if self._cam_state == "stopped":
                return False
            self._cam_state = "stopping"
            self._manual_cam_stop = True
            self._last_stop_ts = time.monotonic()
            shell = self._shell

        try:
            self._emit("Stopping cameras...")
            shell.send("\x03")
            time.sleep(0.15)
            if self.stop_cmd:
                # run the cleanup through a separate SSH exec, so spawned camera processes are stopped too
                threading.Thread(target=self._run_stop_cleanup, args=(shell,), name="jetson-stop", daemon=True).start()
            else:
                shell.send("pkill -f ustreamer >/dev/null 2>&1; pkill -f ffmpeg >/dev/null 2>&1 || true\n")
            threading.Thread(target=self._wait_cameras_down, name="jetson-cam-down", daemon=True).start()
            return True
        except Exception as exc:
            with self._lock:
                self._cam_state = "failed"
            self._emit(f"Failed to stop cameras: {exc}")
            self._handle_ssh_drop("Lost SSH while stopping cameras")
            return False

    def _run_stop_cleanup(self, shell):
        """Run stop_cmd over a separate SSH exec (a dead script's children may still hold the cameras)."""
        try:
            self._exec_remote(self.stop_cmd, timeout=4.0)
        except Exception as exc:
            self._emit(f"Camera cleanup command failed: {exc}")

    def _wait_cameras_down(self):
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not self._stop_all.is_set():
            time.sleep(0.4)
            with self._lock:
                if self._ssh_state != "connected":
                    return
            if self._check_cameras_running() is False:
                with self._lock:
                    if self._ssh_state == "connected":
                        self._cam_state = "stopped"
                self._emit("Cameras stopped")
                return
        with self._lock:
            if self._ssh_state == "connected" and self._cam_state == "stopping":
                self._cam_state = "stopped"
        self._emit("Cameras stopped")

    def _check_cameras_running(self):
        if self.check_cmd:
            out = self._exec_remote(self.check_cmd, timeout=2.5)
            if out is not None and out.strip():
                low = out.strip().lower()
                if low in ("1", "true", "running", "yes", "ok"):
                    return True
                if low in ("0", "false", "stopped", "no"):
                    return False
        if not self.camera_ports:
            return False
        return any(_is_port_open(self.host, int(p), timeout=0.25) for p in self.camera_ports)

    # ------------------------------------------------------------------
    # Temperatures & Fan Mode ("auto" | "maximum")
    # ------------------------------------------------------------------
    def refresh_temperatures(self) -> bool:
        with self._lock:
            if self._ssh_state != "connected" or self._client is None:
                return False
        threading.Thread(target=self._read_temperatures_once, name="jetson-temp", daemon=True).start()
        return True

    def _read_temperatures_once(self):
        out = self._exec_remote(self.temps_cmd, timeout=3.5)
        if not out:
            return
        cpu_c, gpu_c, fallback_c = None, None, None
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            # accept both "name=value" and "name value" (the two formats the settings can produce)
            if "=" in line:
                zone, raw_val = line.split("=", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) < 2:
                    continue
                zone, raw_val = parts
            zone_l = zone.strip().lower()
            try:
                val = float(raw_val.strip())
            except ValueError:
                continue
            if abs(val) > 200.0:
                val = val / 1000.0
            if val <= 0 or val > 150:
                continue
            val = round(val, 1)
            if fallback_c is None:
                fallback_c = val
            if "gpu" in zone_l and gpu_c is None:
                gpu_c = val
            elif gpu_c is None and "gpu" not in zone_l and "fan" not in zone_l and \
                    ("cpu" in zone_l or "soc" in zone_l or "thermal" in zone_l) and cpu_c is None:
                cpu_c = val

        if cpu_c is None:
            cpu_c = fallback_c
        if gpu_c is None:
            gpu_c = cpu_c

        with self._lock:
            if cpu_c is not None:
                self._cpu_temp_c = cpu_c
            if gpu_c is not None:
                self._gpu_temp_c = gpu_c

    def set_fan_mode(self, mode: str) -> bool:
        if mode not in ("auto", "maximum"):
            return False
        with self._lock:
            if self._ssh_state != "connected" or self._client is None:
                return False
            self._fan_mode = f"setting_{mode}"
        self._emit(f"Fan mode -> {mode}")
        threading.Thread(target=self._fan_worker, args=(mode,), name="jetson-fan", daemon=True).start()
        return True

    def _fan_worker(self, mode: str):
        base_cmd = self.fan_max_cmd if mode == "maximum" else self.fan_auto_cmd
        escaped = base_cmd.replace("'", "'\"'\"'")
        wrapped = f"printf '%s\\n' '{self.password}' | sudo -S sh -c '{escaped}'"
        out = self._exec_remote(wrapped, timeout=6.0)
        if out is not None:
            with self._lock:
                self._fan_mode = mode
        else:
            with self._lock:
                self._fan_mode = f"failed_{mode}"
            self._emit(f"Fan mode {mode} failed")

    # ------------------------------------------------------------------
    # Background Auto-Connect & Polling Loops
    # ------------------------------------------------------------------
    def _auto_loop(self):
        while not self._stop_all.is_set():
            time.sleep(max(0.5, self.auto_retry_s))
            if self._stop_all.is_set() or not self.auto_connect:
                continue
            with self._lock:
                state = self._ssh_state
                manual_off = self._manual_disconnect
                cam_state = self._cam_state
                manual_cam_stop = self._manual_cam_stop
                auto_start = self.auto_start_cameras

            if state == "connected":
                if auto_start and not manual_cam_stop and cam_state == "stopped":
                    self.start_cameras()
            elif not manual_off and state == "disconnected":
                if _is_port_open(self.host, self.port, timeout=0.5):
                    self.connect()
            elif not manual_off and state == "failed":
                # auto-retry a failed attempt, but never during the cooldown right after a manual action
                if time.monotonic() - max(self._last_start_ts, self._last_stop_ts) >= self.auto_retry_s:
                    if _is_port_open(self.host, self.port, timeout=0.5):
                        self.connect()

    def _poll_loop(self):
        while not self._stop_all.is_set():
            time.sleep(max(0.5, self.poll_s))
            if self._stop_all.is_set():
                continue
            with self._lock:
                connected = self._ssh_state == "connected"
                cam_state = self._cam_state
                elapsed_start = time.monotonic() - self._last_start_ts
                elapsed_stop = time.monotonic() - self._last_stop_ts
            if not connected:
                continue

            self._read_temperatures_once()
            running = self._check_cameras_running()

            with self._lock:
                if self._ssh_state != "connected":
                    continue
                if cam_state == "starting" and not running and elapsed_start < 8.0:
                    continue
                if cam_state == "stopping" and running and elapsed_stop < 4.0:
                    continue
                self._cam_state = "running" if running else "stopped"

    def _exec_remote(self, cmd: str, timeout: float = 4.0):
        with self._lock:
            client = self._client
            connected = self._ssh_state == "connected"
        if not connected or client is None:
            return None
        try:
            _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
            out = stdout.read().decode("utf-8", errors="replace").strip()
            err = stderr.read().decode("utf-8", errors="replace").strip()
            if out:
                return out
            if err and "[sudo] password" not in err.lower():
                return ""
            return ""
        except Exception as exc:
            if not self._stop_all.is_set():
                self._handle_ssh_drop(f"Jetson SSH error: {exc}")
            return None