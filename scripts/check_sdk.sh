#!/usr/bin/env bash
# Compile-only: no link, no dlopen, no MotorApi construction or execution.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c - <<'HASH'
da796a83b28119bdc061110763e11a9122551b8f78c6cb29d5b29f6912656324  /kepler/sdk/include/kpl/ethercat_comm/motor_api.h
56c86565b093d2c0e43dbf5f44fbb8b66b1447c31b8e6bf99b22bc90855624db  /kepler/sdk/include/kpl/ethercat_comm/linear_angle_convertor.h
HASH
inc=()
for d in sensor_msgs std_msgs builtin_interfaces rosidl_runtime_cpp rosidl_runtime_c rosidl_typesupport_interface rcutils; do
  inc+=("-I/opt/ros/humble/include/$d")
done
g++ -std=c++17 -fsyntax-only -I/kepler/sdk/include -I/usr/include/eigen3 "${inc[@]}" deploy/motor_api_contract.cpp
