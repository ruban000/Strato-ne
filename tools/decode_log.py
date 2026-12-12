#!/usr/bin/env python3
"""Expand Strato log phrase references created by the file logger.

Usage: python3 tools/decode_log.py emulation.log [decoded.log]
"""
import argparse
import re
from pathlib import Path

DEFINITION = re.compile(r"^#DICT (\d+) = (.*)$")
REFERENCE = re.compile(r"\((\d+)\)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + ".decoded" + args.input.suffix)

    dictionary = {}
    with args.input.open("r", encoding="utf-8", errors="replace") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            match = DEFINITION.match(line.rstrip("\r\n"))
            if match:
                dictionary[match.group(1)] = match.group(2)
                continue
            target.write(REFERENCE.sub(lambda item: dictionary.get(item.group(1), item.group(0)), line))

    print(f"Decoded log written to: {output}")


if __name__ == "__main__":
    main()
