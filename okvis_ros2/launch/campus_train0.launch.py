# SPDX-License-Identifier: BSD-3-Clause
"""VBR campus_train0. Start OKVIS/RViz, play the bag, or do both in one launch."""

import signal
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo,
                            OpaqueFunction, RegisterEventHandler, Shutdown, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import matches_action
from launch.events.process import SignalProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _write_settings(share, out, fusion, rviz, final_ba=False):
    vbr = share / 'config/vbr'
    text = (vbr / 'okvis2-campus-train0-mono-superpoint-lightglue-moge.yaml').read_text()
    if fusion:
        # Keep the monocular camera, IMU, and tracking settings. Copy only the
        # calibrated LiDAR section, preserving OpenCV's YAML header and numbers.
        driving = (vbr / 'okvis2-lidar-driving.yaml').read_text()
        start = driving.index('\nlidar:\n')
        end = driving.index('\ncamera_parameters:', start)
        at = text.index('\ncamera_parameters:')
        text = text[:at] + driving[start:end] + text[at:]
        if 'enable_submapping: false' not in text:
            raise ValueError('Unexpected campus_train0 submapping setting')
        text = text.replace('enable_submapping: false', 'enable_submapping: true')
    if final_ba:
        text = text.replace('do_final_ba: false', 'do_final_ba: true')
        text = text.replace('memory_bounded: true', 'memory_bounded: false')
        if 'do_final_ba: true' not in text or 'memory_bounded: false' not in text:
            raise ValueError('Unexpected campus_train0 final BA settings')
    (out / 'node.yaml').write_text(text)
    se = 'se2-campus-train0-planes.yaml' if fusion else 'se2-lidar-driving.yaml'
    (out / 'se.yaml').write_bytes((vbr / se).read_bytes())
    if rviz:
        settings = yaml.safe_load((share / 'config/rviz2/campus_train0.rviz').read_text())
        if not fusion:
            manager = settings['Visualization Manager']
            manager['Displays'] = [d for d in manager['Displays'] if d['Name'] != 'Ouster']
        (out / 'campus.rviz').write_text(yaml.safe_dump(settings, sort_keys=False))


def _launch(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    action = arg('action')
    fusion = arg('mode') == 'fusion'
    rviz = arg('rviz').lower() == 'true'
    actions = []
    if action != 'node':
        bag = Path(arg('bag')).expanduser().resolve()
        if not (bag / 'metadata.yaml').is_file():
            raise FileNotFoundError(f'No rosbag2 metadata in {bag}')
        topics = ['/camera_left/image_raw', '/imu/data']
        if fusion:
            topics.append('/ouster/points')
        player = ExecuteProcess(
            cmd=['ros2', 'bag', 'play', str(bag), '--read-ahead-queue-size', '160',
                 '--rate', '1', '--clock', '30', '--disable-keyboard-controls',
                 '--playback-duration', arg('duration'), '--delay', '5' if action == 'all' else '2',
                 '--topics', *topics], output='screen', name='campus_player')
        if action == 'play':
            return [player]

    root = Path(arg('root')).expanduser().resolve()
    for filename in ['superpoint_960x800.engine', 'superpoint_lightglue_512.engine',
                     'moge-2-vits-normal-280x140.engine']:
        if not (root / 'model' / filename).is_file():
            raise FileNotFoundError(f'Missing model/{filename}. Set root:=<OKVIS2-X source directory>')
    share = Path(get_package_share_directory('okvis'))
    base = Path(arg('results')).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"campus-{arg('mode')}-", dir=base))
    final_ba = arg('final_ba') == 'true'
    _write_settings(share, out, fusion, rviz, final_ba)
    if final_ba:
        (out / 'model').symlink_to(root / 'model', target_is_directory=True)
    env = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', GLOG_logtostderr='1',
               OKVIS_CERES_CUDA='0', OKVIS_LIDAR_CUDA='1', OKVIS_CUDA_PREPROCESS='1',
               OKVIS_CUDA_LIGHTGLUE='1', OKVIS_HFNET_CUDA='1', OKVIS_CUDA_SP_HOST_NORM='1',
               OKVIS_CUDA_MAP='0', OKVIS_CUDA_RANSAC='0', OKVIS_ROOT_BA=arg('root_ba'),
               OKVIS_ROOT_GLOBAL=arg('root_global'), OKVIS_ROOT_THREADS=arg('root_threads'),
               OKVIS_ROOT_MARGINAL='1' if arg('root_marginal') == 'true' else '0',
               OKVIS_LIDAR_GLOBAL_ONLY='1', OKVIS_LIDAR_GROUP_WEIGHT='1',
               OKVIS_PRUNE_FIXED_LIDAR='1', OKVIS_FRAME_TIMING='0')
    executable = arg('executable')
    if executable == 'auto':
        folder = Path(get_package_prefix('okvis')) / 'lib/okvis'
        use_root = (arg('root_ba') not in ('0', '1', 'mixed') or arg('root_global') != '0'
                    or arg('root_marginal') == 'true')
        optimized = 'okvis2x_node_root' if use_root else 'okvis2x_node_campus'
        executable = optimized if (folder / optimized).is_file() else 'okvis2x_node_subscriber'
    slam = Node(
        package='okvis', executable=executable, namespace='okvis', name='okvis',
        cwd=str(out if final_ba else root), additional_env=env, output={'both': 'own_log'},
        parameters=[{'config_filename': str(out / 'node.yaml'),
                     'se_config_filename': str(out / 'se.yaml'), 'csv_path': str(out),
                     'lidar_reliable_replay': fusion, 'image_transport': 'raw',
                     'publish_body_tf': rviz, 'global_lidar_pcd.enabled': False}],
        remappings=[('/okvis/cam0/image_raw', '/camera_left/image_raw'),
                    ('/okvis/imu0', '/imu/data'), ('/okvis/lidar', '/ouster/points')])

    def on_slam_exit(event, ctx):
        if ctx.is_shutdown:
            return []
        if event.returncode != 0:
            return [Shutdown(reason=f'OKVIS failed ({event.returncode}). Check its ROS launch log.')]
        return [LogInfo(msg=f'Trajectory: {out}/okvis2-final_trajectory.csv')]

    actions += [LogInfo(msg=f"campus_train0 {arg('mode')} | {executable} | output: {out}"),
                RegisterEventHandler(OnProcessExit(target_action=slam, on_exit=on_slam_exit)), slam]
    if rviz:
        if fusion:
            # In this dataset T_BS * T_SL is identity. The raw cloud is stamped
            # os_sensor. The moving world -> body TF comes from OKVIS.
            actions.append(Node(
                package='tf2_ros', executable='static_transform_publisher', name='campus_os_sensor',
                arguments=['--frame-id', 'body', '--child-frame-id', 'os_sensor']))
        actions.append(Node(
            package='rviz2', executable='rviz2', name='campus_rviz',
            arguments=['-d', str(out / 'campus.rviz')], parameters=[{'use_sim_time': True}],
            on_exit=Shutdown(reason='RViz closed')))
    if action == 'all':
        # Drain callbacks and run final graph optimization. Keep RViz open for inspection.
        def on_play_exit(event, ctx):
            if ctx.is_shutdown:
                return []
            if event.returncode != 0:
                return [Shutdown(reason='Bag playback failed')]
            return [TimerAction(period=3.0, actions=[EmitEvent(event=SignalProcess(
                signal_number=signal.SIGINT, process_matcher=matches_action(slam)))])]

        actions += [RegisterEventHandler(OnProcessExit(target_action=player, on_exit=on_play_exit)),
                    player]
    return actions


def generate_launch_description():
    root = Path(__file__).resolve().parents[2]
    if not (root / 'model').is_dir():
        root = Path.cwd()
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='fusion', choices=['vio', 'fusion']),
        DeclareLaunchArgument('action', default_value='node', choices=['node', 'play', 'all'],
                              description='Node and RViz, player only, or automatic replay'),
        DeclareLaunchArgument('root_ba', default_value='0',
                              choices=['0', '1', 'mixed', 'native', 'native-fp32', 'cuda', 'cuda-fp32']),
        DeclareLaunchArgument('root_global', default_value='0',
                              choices=['0', 'native', 'native-fp32', 'cuda', 'cuda-fp32']),
        DeclareLaunchArgument('root_threads', default_value='1'),
        DeclareLaunchArgument('root_marginal', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('final_ba', default_value='false', choices=['true', 'false'],
                              description='Keep full history and solve visual-inertial BA at shutdown'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('bag', default_value=str(Path.home() / 'slam_data/vbr/campus_train0')),
        DeclareLaunchArgument('duration', default_value='-1', description='Seconds or -1 for full bag'),
        DeclareLaunchArgument('root', default_value=str(root), description='Source tree with model/'),
        DeclareLaunchArgument('results', default_value=str(Path.home() / '.ros/okvis')),
        DeclareLaunchArgument('executable', default_value='auto',
                              description='Package executable or auto for local side-by-side builds'),
        OpaqueFunction(function=_launch),
    ])
