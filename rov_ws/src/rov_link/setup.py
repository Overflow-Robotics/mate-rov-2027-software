from setuptools import find_packages, setup

package_name = 'rov_link'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rov',
    maintainer_email='rov@example.com',
    description='UDP bridge to the topside and the sensor simulator',
    license='MIT',
    entry_points={
        'console_scripts': [
            'udp_bridge = rov_link.udp_bridge:main',
            'sensor_sim = rov_link.sensor_sim:main',
        ],
    },
)
