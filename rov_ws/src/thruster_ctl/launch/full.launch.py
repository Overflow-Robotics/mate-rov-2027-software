from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # No display node: topside.py shows the thruster line live (debug with: ros2 topic echo /rov_power)
    return LaunchDescription([
        Node(package='rov_link', executable='udp_bridge', name='udp_bridge'),
        Node(package='rov_link', executable='sensor_sim', name='sensor_sim'),
        # joy_to_pilot now writes /pilot_raw; orientation_remap turns it into /pilot_cmd for mode_manager
        Node(package='thruster_ctl', executable='joy_to_pilot', name='joy_to_pilot',
             remappings=[('pilot_cmd', 'pilot_raw')]),
        Node(package='thruster_ctl', executable='orientation_remap', name='orientation_remap',
             output='screen'),   # only 2 cameras? add: parameters=[{'modes': ['FRONT', 'REAR']}]
        Node(package='thruster_ctl', executable='mode_manager', name='mode_manager', output='screen'),
        Node(package='thruster_ctl', executable='tam_mixer', name='tam_mixer'),
        Node(package='thruster_ctl', executable='slew_limiter', name='slew_limiter'),
    ])
