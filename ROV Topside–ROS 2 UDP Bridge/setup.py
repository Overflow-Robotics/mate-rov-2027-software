from setuptools import find_packages, setup

package_name = 'rov_link'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yahiaaymann',
    maintainer_email='yahiaaymann@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'udp_bridge = rov_link.udp_bridge:main',
            'sensor_sim = rov_link.sensor_sim:main',
        ],
    },
)
