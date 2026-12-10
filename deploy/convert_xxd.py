#!/usr/bin/env python3
"""Convert a .tflite file into a C array pair (.h/.cc) for TFLite Micro firmware.

Fixes a bug in convert_xxd.sh where the generated *_len symbol lost its
value (`sed` dropped the RHS entirely, leaving a bare `name_len;`).
"""
import sys


def main():
    tflite_path, base, sym = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(tflite_path, "rb") as f:
        data = f.read()

    with open(f"{base}.cc", "w") as f:
        f.write(f'#include "{base.split("/")[-1]}.h"\n\n')
        f.write(f"alignas(8) const uint8_t {sym}[] = {{\n")
        for i in range(0, len(data), 12):
            chunk = data[i:i + 12]
            f.write("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
        f.write("};\n")
        f.write(f"const uint32_t {sym}_len = {len(data)};\n")

    with open(f"{base}.h", "w") as f:
        f.write("#pragma once\n#include <cstdint>\n")
        f.write(f"extern const uint8_t   {sym}[];\n")
        f.write(f"extern const uint32_t  {sym}_len;\n")

    print(f"Written: {base}.h  {base}.cc  ({len(data)} bytes)")


if __name__ == "__main__":
    main()
