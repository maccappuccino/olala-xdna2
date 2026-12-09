#!/usr/bin/env bash
set -eu

uname -sr
lscpu | awk -F: '/^Model name:|^CPU\(s\):|^Core\(s\) per socket:/ {print}'
free -h
df -h .

shopt -s nullglob
for device in /sys/class/accel/accel[0-9]* /sys/class/drm/renderD[0-9]*; do
    printf '\n%s\n' "$device"
    for attribute in vendor device revision vbnv fw_version; do
        if [[ -f "$device/device/$attribute" && -r "$device/device/$attribute" ]]; then
            printf '  %s: %s\n' "$attribute" "$(cat "$device/device/$attribute")"
        fi
    done
    if [[ -L "$device/device/driver" ]]; then
        printf '  driver: %s\n' "$(basename "$(readlink "$device/device/driver")")"
    fi
    case "$device" in
        */accel/*) node="/dev/accel/${device##*/}" ;;
        */drm/*) node="/dev/dri/${device##*/}" ;;
    esac
    if [[ ! -c "$node" ]]; then
        printf '  %s: absent from this session\n' "$node"
    elif [[ -r "$node" && -w "$node" ]]; then
        printf '  %s: read/write permissions visible\n' "$node"
    else
        printf '  %s: read/write permissions unavailable\n' "$node"
    fi
done
