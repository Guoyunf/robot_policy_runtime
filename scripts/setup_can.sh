#!/usr/bin/env bash
set -euo pipefail

CAN_NAME="${1:-can0}"
BITRATE="${2:-1000000}"

if ! command -v ip >/dev/null 2>&1; then
    echo "error: iproute2 is required (the 'ip' command was not found)" >&2
    exit 1
fi

if ! ip link show "$CAN_NAME" >/dev/null 2>&1; then
    echo "error: CAN interface '$CAN_NAME' was not found" >&2
    echo "hint: inspect interfaces with: ip -br link show type can" >&2
    exit 1
fi

echo "Configuring $CAN_NAME at ${BITRATE} bit/s"
sudo ip link set "$CAN_NAME" down
sudo ip link set "$CAN_NAME" type can bitrate "$BITRATE"
sudo ip link set "$CAN_NAME" up
ip -details link show "$CAN_NAME"
