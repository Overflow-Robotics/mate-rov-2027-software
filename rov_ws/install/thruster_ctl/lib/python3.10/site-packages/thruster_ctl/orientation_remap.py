#!/usr/bin/env python3
"""orientation_remap: camera-relative controls (one mode per camera direction).

    joy_to_pilot --/pilot_raw--> [orientation_remap] --/pilot_cmd--> mode_manager

In : /pilot_raw (Twist, from joy_to_pilot, REP-103: x forward, y LEFT, z up, yaw CCW)
     /joy       (Joy, only to read the mode buttons)
     /armed     (Bool, from mode_manager; used to fall back to the start mode on disarm)
Out: /pilot_cmd   (Twist, remapped, same convention)  <- what mode_manager already reads
     /camera_mode (String: FRONT / RIGHT / REAR / LEFT, repeated at 2 Hz for the displays)
Services (std_srvs/Trigger): /camera_mode/next  /camera_mode/front   (same code as the buttons)

The pilot's stick is interpreted in the FRAME OF THE CAMERA THEY ARE LOOKING THROUGH:
  mode   camera looks   pilot x,y  ->  ROV x,y
  FRONT  forward        (x, y)         (x, y)
  RIGHT  to the right   (x, y)         (y, -x)
  REAR   backward       (x, y)         (-x, -y)
  LEFT   to the left    (x, y)         (-y, x)
Heave (z) and yaw never change: turning the frame about the vertical axis cannot flip them.

IMPORTANT: /pilot_cmd is published ONLY when a /pilot_raw message arrives (never from a timer).
mode_manager treats every /pilot_cmd as a link heartbeat, so if the topside stops, or this node
dies, /pilot_cmd goes silent and the existing watchdog still DISARMS.

Self-test of the maths (no ROS graph needed):  python3 orientation_remap.py --selftest
"""
import sys

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

ORDER = ['FRONT', 'RIGHT', 'REAR', 'LEFT']      # order used by the "next" button


def remap(mode, x, y):
    """(x forward, y left) as the pilot sees it -> (x, y) in the ROV frame."""
    if mode == 'FRONT':
        return x, y
    if mode == 'RIGHT':
        return y, -x
    if mode == 'REAR':
        return -x, -y
    if mode == 'LEFT':
        return -y, x
    raise ValueError(mode)


def selftest():
    # (mode, pilot x, pilot y, expected ROV x, expected ROV y)
    cases = [
        ('FRONT', 1, 0, 1, 0), ('FRONT', 0, 1, 0, 1),     # forward->forward, left->left
        ('REAR', 1, 0, -1, 0), ('REAR', 0, 1, 0, -1),     # forward->backward, left->right
        ('LEFT', 1, 0, 0, 1), ('LEFT', 0, 1, -1, 0),      # forward->left, left->backward
        ('RIGHT', 1, 0, 0, -1), ('RIGHT', 0, 1, 1, 0),    # forward->right, left->forward
    ]
    good = 0
    for mode, x, y, ex, ey in cases:
        gx, gy = remap(mode, x, y)
        ok = abs(gx - ex) < 1e-9 and abs(gy - ey) < 1e-9
        good += ok
        print(f'  {"OK  " if ok else "FAIL"} {mode:5s} pilot ({x:+d},{y:+d}) -> ROV ({gx:+.0f},{gy:+.0f})'
              f'  expected ({ex:+d},{ey:+d})')
    print(f'{good}/{len(cases)} passed')
    return good == len(cases)


class OrientationRemap(Node):
    def __init__(self):
        super().__init__('orientation_remap')
        self.declare_parameter('start_mode', 'FRONT')
        self.declare_parameter('modes', ORDER)            # remove modes the ROV has no camera for
        self.declare_parameter('btn_next', 5)             # RB: next camera mode
        self.declare_parameter('btn_front', 4)            # LB: back to FRONT
        self.declare_parameter('switch_deadband', 0.1)    # sticks must be inside this to switch
        self.declare_parameter('reset_on_disarm', True)   # every new arm starts in start_mode

        start = self.get_parameter('start_mode').value
        self.mode = start if start in ORDER else 'FRONT'
        self.raw = Twist()
        self.armed = False
        self.prev = {'btn_next': 0, 'btn_front': 0}

        self.pub = self.create_publisher(Twist, 'pilot_cmd', 10)
        self.mode_pub = self.create_publisher(String, 'camera_mode', 10)
        self.create_subscription(Twist, 'pilot_raw', self.on_raw, 10)
        self.create_subscription(Joy, 'joy', self.on_joy, 10)
        self.create_subscription(Bool, 'armed', self.on_armed, 10)
        self.create_service(Trigger, 'camera_mode/next', self.srv_next)
        self.create_service(Trigger, 'camera_mode/front', self.srv_front)
        self.create_timer(0.5, self.publish_mode)         # the MODE may be timer-published; the COMMAND may not
        self.get_logger().info(f'orientation_remap ready, camera mode {self.mode}')

    # ------------------------------------------------------------ the remap
    def on_raw(self, msg):
        self.raw = msg
        x, y = remap(self.mode, msg.linear.x, msg.linear.y)
        out = Twist()
        out.linear.x, out.linear.y = x, y
        out.linear.z = msg.linear.z          # heave unchanged
        out.angular = msg.angular            # yaw unchanged
        self.pub.publish(out)                # published ONLY because a raw packet arrived

    # ------------------------------------------------------- mode switching
    def centred(self):
        db = self.get_parameter('switch_deadband').value
        p = self.raw
        return all(abs(v) < db for v in (p.linear.x, p.linear.y, p.linear.z, p.angular.z))

    def enabled(self):
        en = [m for m in ORDER if m in list(self.get_parameter('modes').value)]
        return en or ['FRONT']

    def request(self, target):
        if target not in self.enabled():
            return False, f'{target} is not an enabled mode'
        if target == self.mode:
            return True, self.mode
        if not self.centred():
            return False, 'centre the sticks first (a mode change while moving would jolt the ROV)'
        self.get_logger().warn(f'camera mode {self.mode} -> {target}')
        self.mode = target
        self.publish_mode()
        return True, target

    def next_mode(self):
        en = self.enabled()
        i = en.index(self.mode) if self.mode in en else -1
        return en[(i + 1) % len(en)]

    def srv_next(self, _req, res):
        res.success, res.message = self.request(self.next_mode())
        return res

    def srv_front(self, _req, res):
        res.success, res.message = self.request('FRONT')
        return res

    def on_joy(self, msg):
        for key, target in (('btn_next', None), ('btn_front', 'FRONT')):
            i = self.get_parameter(key).value
            pressed = msg.buttons[i] if 0 <= i < len(msg.buttons) else 0
            if pressed and not self.prev[key]:                   # rising edge only
                ok, why = self.request(target or self.next_mode())
                if not ok:
                    self.get_logger().warn(why, throttle_duration_sec=1.0)
            self.prev[key] = pressed

    def on_armed(self, msg):
        if self.armed and not msg.data and self.get_parameter('reset_on_disarm').value:
            start = self.get_parameter('start_mode').value
            if self.mode != start and start in ORDER:
                self.get_logger().warn(f'disarmed -> camera mode back to {start}')
                self.mode = start
        self.armed = msg.data

    def publish_mode(self):
        self.mode_pub.publish(String(data=self.mode))


def main():
    if '--selftest' in sys.argv:
        sys.exit(0 if selftest() else 1)
    rclpy.init()
    node = OrientationRemap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
