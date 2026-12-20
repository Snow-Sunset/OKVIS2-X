#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Extract the VBR left camera and primary IMU from a ROS 2 MCAP bag for OKVIS."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, Imu

LEFT = "/camera_left/image_raw"
IMU = "/imu/data"


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["#timestamp", *header])
        for ns in sorted(rows):
            writer.writerow([ns, *rows[ns]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="ROS 2 bag directory containing metadata.yaml")
    parser.add_argument("output", type=Path, help="New directory for cam0 and imu0")
    parser.add_argument("--max-frames", type=int, help="Extract only an initial segment")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory to avoid mixing recordings")

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    topics = {topic.name for topic in reader.get_all_topics_and_types()}
    if not {LEFT, IMU}.issubset(topics):
        parser.error(f"Expected {LEFT} and {IMU}")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[LEFT, IMU]))
    images = args.output / "cam0/data"
    images.mkdir(parents=True)
    (args.output / "imu0").mkdir()
    cv2.setNumThreads(1)
    cam, imu = {}, {}
    duplicates = 0
    while reader.has_next():
        topic, payload, _ = reader.read_next()
        msg = deserialize_message(payload, Image if topic == LEFT else Imu)
        ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if topic == LEFT:
            if args.max_frames and len(cam) >= args.max_frames:
                # Keep IMU samples through the last selected exposure.
                if imu and max(imu) > max(cam):
                    break
                continue
            if msg.encoding != "bayer_rggb8":
                raise ValueError(f"Expected Bayer RGGB8, got {msg.encoding}")
            raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            gray = cv2.cvtColor(raw[:, :msg.width], cv2.COLOR_BayerRGGB2GRAY)
            name = f"{ns}.pgm"
            if not cv2.imwrite(str(images / name), gray):
                raise OSError(f"Failed to write {name}")
            duplicates += ns in cam
            cam[ns] = (name,)
        else:
            w, a = msg.angular_velocity, msg.linear_acceleration
            duplicates += ns in imu
            imu[ns] = (w.x, w.y, w.z, a.x, a.y, a.z)

    if not cam or not imu:
        raise ValueError("Missing input samples")
    write_csv(images.parent / "data.csv", ["filename"], cam)
    write_csv(args.output / "imu0/data.csv", ["wx", "wy", "wz", "ax", "ay", "az"], imu)
    print(f"{len(cam)} left images, {len(imu)} IMU samples, {duplicates} duplicates (last kept)")


if __name__ == "__main__":
    main()
