#!/usr/bin/env python3
"""joy_to_pilot: /joy (from udp_bridge)  ->  /pilot_raw (Twist, -1..1) + buttons.

Conversion to the REP-103 convention used by mode_manager and tam_mixer
(x forward, y LEFT, z up, yaw CCW positive):
  surge =  -axis1 (stick up = -1 in pygame)     sway = -axis0 (stick right = right = -y)
  yaw   =  -axis2 (stick right = clockwise = -) heave = -axis3 (stick up = up)

Xbox 360 via pygame buttons: A=0 B=1 X=2 Y=3 LB=4 RB=5 Back=6 Start=7
  A      toggles the grippers OPEN / CLOSED          -> /gripper_state (String)
  Start  HOLD 5 s = arm      Back  HOLD 5 s = disarm  (-> mode_manager services)
  X / Y  depth hold / heading hold (instant)
  B, A's old "manual" function: btn_manual is OFF (-1); set btn_manual:=1 to put it on B.
  LB / RB belong to orientation_remap (camera modes).

While Start/Back is held, /button_hold carries a progress text for the topside panel.
"""
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from std_msgs.msg import String
from std_srvs.srv import Trigger

BUTTON_SERVICES = {          # parameter name -> service
    'btn_arm': '/arm',
    'btn_disarm': '/disarm',
    'btn_manual': '/mode/manual',
    'btn_depth_hold': '/mode/depth_hold',
    'btn_heading_hold': '/mode/heading_hold',
}
HOLD_PARAM = {'btn_arm': 'hold_arm_s', 'btn_disarm': 'hold_disarm_s'}   # buttons that must be HELD
HOLD_LABEL = {'btn_arm': 'ARMING: hold Start', 'btn_disarm': 'DISARMING: hold Back'}
STALE_JOY_S = 0.5            # no /joy for this long -> a button that was "held" counts as released


class JoyToPilot(Node):
    def __init__(self):
        super().__init__('joy_to_pilot')
        self.declare_parameter('deadzone', 0.08)
        for name, idx in (('axis_surge', 1), ('axis_sway', 0), ('axis_yaw', 2), ('axis_heave', 3)):
            self.declare_parameter(name, idx)
        for name, idx in (('btn_arm', 7), ('btn_disarm', 6), ('btn_manual', -1),
                          ('btn_depth_hold', 2), ('btn_heading_hold', 3), ('btn_gripper', 0)):
            self.declare_parameter(name, idx)
        self.declare_parameter('hold_arm_s', 5.0)       # seconds Start must be held (0 = instant)
        self.declare_parameter('hold_disarm_s', 5.0)    # seconds Back must be held (0 = instant)
        self.declare_parameter('gripper_start', 'CLOSED')

        self.pub = self.create_publisher(Twist, 'pilot_cmd', 10)
        self.hold_pub = self.create_publisher(String, 'button_hold', 10)
        self.gripper_pub = self.create_publisher(String, 'gripper_state', 10)
        self.create_subscription(Joy, 'joy', self.on_joy, 10)
        self.btn_clients = {k: self.create_client(Trigger, v) for k, v in BUTTON_SERVICES.items()}

        self.prev = {k: 0 for k in list(BUTTON_SERVICES) + ['btn_gripper']}
        self.hold_start = {k: None for k in HOLD_PARAM}
        self.hold_done = {k: False for k in HOLD_PARAM}
        self.last_joy = None
        self.last_hold_text = ''

        start = str(self.get_parameter('gripper_start').value).upper()
        self.gripper = 'OPEN' if start == 'OPEN' else 'CLOSED'
        self.create_timer(0.5, self.publish_gripper)    # repeated so late listeners get it too
        self.publish_gripper()

    # ---------------------------------------------------------------- helpers
    def axis(self, axes, param):
        i = self.get_parameter(param).value
        v = axes[i] if 0 <= i < len(axes) else 0.0
        dz = self.get_parameter('deadzone').value
        return 0.0 if abs(v) < dz else max(-1.0, min(1.0, v))

    def button(self, msg, key):
        i = self.get_parameter(key).value
        return msg.buttons[i] if 0 <= i < len(msg.buttons) else 0

    def publish_gripper(self):
        self.gripper_pub.publish(String(data=self.gripper))

    def toggle_gripper(self):
        self.gripper = 'OPEN' if self.gripper == 'CLOSED' else 'CLOSED'
        self.get_logger().info(f'gripper -> {self.gripper}')
        self.publish_gripper()

    # ------------------------------------------------------------------ /joy
    def on_joy(self, msg):
        now = time.monotonic()
        if self.last_joy is not None and now - self.last_joy > STALE_JOY_S:
            for k in HOLD_PARAM:                 # a gap in the packets must never count as "still held"
                self.hold_start[k] = None
                self.hold_done[k] = False
        self.last_joy = now

        t = Twist()
        t.linear.x = -self.axis(msg.axes, 'axis_surge')
        t.linear.y = -self.axis(msg.axes, 'axis_sway')
        t.linear.z = -self.axis(msg.axes, 'axis_heave')
        t.angular.z = -self.axis(msg.axes, 'axis_yaw')
        self.pub.publish(t)          # every packet = one heartbeat for the watchdog

        progress = ''
        for key, cli in self.btn_clients.items():
            pressed = self.button(msg, key)
            hold_s = float(self.get_parameter(HOLD_PARAM[key]).value) if key in HOLD_PARAM else 0.0
            if hold_s > 0:
                text = self.update_hold(key, cli, pressed, hold_s, now)
                progress = text or progress
            elif pressed and not self.prev[key]:        # instant buttons: rising edge only
                self.call(key, cli)
            self.prev[key] = pressed

        pressed = self.button(msg, 'btn_gripper')
        if pressed and not self.prev['btn_gripper']:
            self.toggle_gripper()
        self.prev['btn_gripper'] = pressed

        if progress or self.last_hold_text:             # tell the topside while holding, then clear it once
            self.hold_pub.publish(String(data=progress))
        self.last_hold_text = progress

    def update_hold(self, key, cli, pressed, hold_s, now):
        """Returns the progress text while the button is being held (and not yet done)."""
        if not pressed:
            self.hold_start[key] = None
            self.hold_done[key] = False
            return ''
        if self.hold_start[key] is None:
            self.hold_start[key] = now
        held = now - self.hold_start[key]
        if not self.hold_done[key] and held >= hold_s:
            self.hold_done[key] = True                  # fires once; release and press again to repeat
            self.call(key, cli)
        if self.hold_done[key]:
            return ''
        return f'{HOLD_LABEL[key]} {held:.1f}/{hold_s:.0f} s'

    def call(self, key, cli):
        if not cli.service_is_ready():
            self.get_logger().warn(f'{key}: service not available (is mode_manager running?)')
            return
        fut = cli.call_async(Trigger.Request())
        fut.add_done_callback(lambda f, k=key: self.get_logger().info(
            f'{k}: {f.result().message}' if f.result() else f'{k}: call failed'))


def main():
    rclpy.init()
    node = JoyToPilot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
