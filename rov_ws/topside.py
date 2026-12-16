"""topside.py - runs on the Windows laptop. Sends the gamepad to the ROV and shows the ROV's
state as 3 LIVE lines that are redrawn in place (never a scrolling print loop).

    python topside.py <wsl-ip> [port]

Line 1:  [MODE|CAMERA] m1..m6 thruster powers | direction
Line 2:  roll / pitch / yaw / depth, gripper state, and the 5 s hold progress for Start / Back
Line 3:  link health over the last 5 s: packets per second, lost packets, longest silence
"""
import json
import os
import shutil
import socket
import sys
import time
from collections import deque

import pygame

HOST = sys.argv[1] if len(sys.argv) > 1 else '127.0.0.1'
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 5005
RATE_HZ = 20
N_LINES = 3
WINDOW = 5.0         # seconds used for the link statistics
STALE_AFTER = 0.5    # show "[no update ...]" after this long without a packet
GIVE_UP_AFTER = 5.0  # show "waiting for telemetry" after this long

os.system('')   # switches on ANSI escape codes in the Windows console (does nothing elsewhere)


class LinkStats:
    """Counts packets, lost packets (gaps in the bridge's seq number) and the longest silence."""
    def __init__(self):
        self.rx = deque()          # arrival times
        self.lost = deque()        # (arrival time, number of packets missing before it)
        self.last_seq = None
        self.t0 = time.monotonic()

    def on_packet(self, now, seq):
        self.rx.append(now)
        if seq is not None:
            if self.last_seq is not None and seq > self.last_seq + 1:
                self.lost.append((now, seq - self.last_seq - 1))
            self.last_seq = seq        # a smaller seq = the bridge restarted: no loss counted
        self._trim(now)

    def _trim(self, now):
        while self.rx and now - self.rx[0] > WINDOW:
            self.rx.popleft()
        while self.lost and now - self.lost[0][0] > WINDOW:
            self.lost.popleft()

    def text(self, now):
        self._trim(now)
        if not self.rx:
            return f'link: no packets in the last {WINDOW:.0f} s'
        times = list(self.rx)
        worst = max([b - a for a, b in zip(times, times[1:])] + [now - times[-1]])
        span = min(WINDOW, max(0.5, now - self.t0))
        lost = sum(n for _, n in self.lost)
        return (f'link ({WINDOW:.0f} s): {len(times) / span:4.1f} packets/s   lost {lost}   '
                f'longest silence {worst:.2f} s')


def line_thrusters(t):
    head = f"[{t.get('mode', '?')}|{t.get('cam', '?')}] "
    m = t.get('m')
    if not m or len(m) != 6:
        return head + 'no thruster data from the slew limiter'
    return (head + '  '.join(f'm{i + 1}={int(v):5d}' for i, v in enumerate(m))
            + f"  |  {t.get('dir', '?')}")


def line_sensors(t):
    line = (f"roll {t.get('roll', 0):7.1f}  pitch {t.get('pitch', 0):7.1f}  "
            f"yaw {t.get('yaw', 0):7.1f}  depth {t.get('depth', 0):5.2f} m"
            f"   GRIPPER: {t.get('grip', '?')}")
    if t.get('hold'):
        line += f"   >> {t['hold']}"
    return line


def build_lines(telemetry, age, stats_text):
    if not telemetry or age > GIVE_UP_AFTER:
        return ['waiting for telemetry from the ROV...', '', stats_text]
    l1, l2 = line_thrusters(telemetry), line_sensors(telemetry)
    if age > STALE_AFTER:              # keep the last values on screen instead of flickering
        l1 += f'   [no update for {age:.1f} s]'
    return [l1, l2, stats_text]        # ALWAYS N_LINES long, so the cursor maths never drifts


def draw(lines):
    """Redraw the panel in place: each line is rewritten and cleared to its end,
    then the cursor goes back up to the first line, ready for the next frame."""
    cols = max(20, shutil.get_terminal_size((100, 20)).columns - 1)   # never wrap a line
    out = ''
    for i, text in enumerate(lines):
        out += '\r' + text[:cols] + '\033[K'
        if i < len(lines) - 1:
            out += '\n'
    out += f'\033[{len(lines) - 1}F'
    sys.stdout.write(out)
    sys.stdout.flush()


def main():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        sys.exit('No joystick found. Plug it in and try again.')
    joy = pygame.joystick.Joystick(0)
    joy.init()
    print(f'Joystick: {joy.get_name()}  ->  {HOST}:{PORT}   (Ctrl+C to quit)\n')

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    stats = LinkStats()
    telemetry, last_telemetry = None, 0.0
    period = 1.0 / RATE_HZ
    try:
        while True:
            t0 = time.monotonic()
            pygame.event.pump()
            axes = [round(joy.get_axis(i), 3) for i in range(joy.get_numaxes())]
            buttons = [joy.get_button(i) for i in range(joy.get_numbuttons())]
            sock.sendto(json.dumps({'axes': axes, 'buttons': buttons}).encode(), (HOST, PORT))

            while True:  # read everything that arrived
                try:
                    data, _ = sock.recvfrom(2048)
                    pkt = json.loads(data.decode())
                except BlockingIOError:
                    break
                except ConnectionResetError:  # Windows "port unreachable" quirk
                    break
                except ValueError:
                    continue  # garbage packet
                now = time.monotonic()
                telemetry, last_telemetry = pkt, now
                stats.on_packet(now, pkt.get('seq'))

            now = time.monotonic()
            draw(build_lines(telemetry, now - last_telemetry, stats.text(now)))
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        sys.stdout.write('\n' * N_LINES + 'Bye\n')


if __name__ == '__main__':
    main()
