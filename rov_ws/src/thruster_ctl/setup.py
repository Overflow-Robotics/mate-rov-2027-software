import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'thruster_ctl'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rov',
    maintainer_email='rov@example.com',
    description='ROV control stack: pilot input, camera modes, mode manager, TAM, soft-start',
    license='MIT',
    entry_points={
        'console_scripts': [
            'joy_to_pilot = thruster_ctl.joy_to_pilot:main',
            'mode_manager = thruster_ctl.mode_manager:main',
            'tam_mixer = thruster_ctl.tam_mixer:main',
            'slew_limiter = thruster_ctl.slew_limiter:main',
            'orientation_remap = thruster_ctl.orientation_remap:main',
        ],
    },
)
