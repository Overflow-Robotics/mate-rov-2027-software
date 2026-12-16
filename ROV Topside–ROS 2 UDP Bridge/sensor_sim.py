import random

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray


class SensorSim(Node):
    def __init__(self):
        super().__init__('sensor_sim')
        self.imu_pub = self.create_publisher(Float32MultiArray, 'imu', 10)
        self.depth_pub = self.create_publisher(Float32, 'depth', 10)
        self.create_timer(0.1, self.tick)  # 10 Hz

    def tick(self):
        imu = Float32MultiArray()
        imu.data = [random.uniform(-15.0, 15.0),   # roll
                    random.uniform(-15.0, 15.0),   # pitch
                    random.uniform(0.0, 360.0)]    # yaw
        self.imu_pub.publish(imu)
        depth = Float32()
        depth.data = random.uniform(0.0, 5.0)
        self.depth_pub.publish(depth)


def main():
    rclpy.init()
    node = SensorSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
