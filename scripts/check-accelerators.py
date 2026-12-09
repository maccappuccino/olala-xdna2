"""Check whether this process can open the selected AMD device nodes."""

import argparse
import errno
import grp
import os
from pathlib import Path
import stat
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("npu", "igpu", "hip", "both"), nargs="?", default="both")
    parser.add_argument("--accel", type=Path, default=Path("/dev/accel/accel0"))
    parser.add_argument("--render", type=Path, default=Path("/dev/dri/renderD128"))
    parser.add_argument("--kfd", type=Path, default=Path("/dev/kfd"))
    args = parser.parse_args()
    targets = {"npu": args.accel, "igpu": args.render}
    if args.target == "hip":
        targets = {"igpu": args.render, "kfd": args.kfd}
    elif args.target != "both":
        targets = {args.target: targets[args.target]}

    failed = False
    for label, path in targets.items():
        info = None
        try:
            info = path.stat()
            if not stat.S_ISCHR(info.st_mode):
                raise OSError(errno.ENODEV, "not a character device")
            fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
        except OSError as error:
            failed = True
            print(f"{label}: {path}: {error.strerror}", file=sys.stderr)
            if (error.errno == errno.EACCES and info is not None
                    and info.st_gid not in {os.getegid(), *os.getgroups()}):
                try:
                    group = grp.getgrgid(info.st_gid).gr_name
                except KeyError:
                    group = str(info.st_gid)
                print(f"  Device group {group!r} is missing from this session. "
                      "Check the account and renew the host session.", file=sys.stderr)
        else:
            os.close(fd)
            print(f"{label}: {path}: open(O_RDWR) OK")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
