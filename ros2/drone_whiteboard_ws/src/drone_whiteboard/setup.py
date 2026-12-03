from setuptools import setup

package_name = 'drone_whiteboard'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jk28',
    maintainer_email='jk28@example.com',
    description='Sensor fusion whiteboard node for the multi-drone coverage project.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sensor_fusion_whiteboard_node = drone_whiteboard.sensor_fusion_whiteboard_node:main',
        ],
    },
)
