#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2024 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Keep the information collected in this script synchronized with `runtime.py`.

# NOTE: this can run as a standalone script, called directly from Python
# (even though it's located inside a package).

__all__ = (
    "url_from_blender",
)


def url_from_blender() -> str:
    import re
    import struct
    import platform
    import subprocess
    import sys
    import urllib.parse
    from pathlib import Path

    print("Collecting system information...")

    os_info = "{:s} {:d} Bits".format(
        platform.platform(),
        struct.calcsize("P") * 8,
    )

    os_type = platform.system()
    script_directory = Path(__file__).parent.resolve()
    if os_type == "Darwin":  # macOS appears as Darwin.
        blender_bin = script_directory.joinpath("../../../../../../MacOS/Thalia")
    elif os_type == "Windows":
        blender_bin = script_directory.joinpath("../../../../../thalia.exe")
    else:  # Linux and other Unix systems.
        blender_bin = script_directory.joinpath("../../../../../thalia")

    try:
        blender_output = subprocess.run(
            (blender_bin, "--version"),
            stdout=subprocess.PIPE,
            encoding="utf-8",
            errors="surrogateescape",
        )
    except Exception as ex:
        sys.stderr.write("{:s}\n".format(str(ex)))
        return ""

    text = blender_output.stdout

    unknown_string = "<unknown>"

    def re_group_or_unknown(m: re.Match[str] | None) -> str:
        if m is None:
            return unknown_string
        return m.group(1)

    # Gather Thalia Sculpt version information.
    values: dict[str, str] = {
        "version": re_group_or_unknown(re.search(r"^(?:Thalia Sculpt|Blender) (.*)", text, flags=re.MULTILINE)),
        "branch": re_group_or_unknown(re.search(r"^\s+build branch: (.*)", text, flags=re.MULTILINE)),
        "commit_date": re_group_or_unknown(re.search(r"^\s+build commit date: (.*)", text, flags=re.MULTILINE)),
        "commit_time": re_group_or_unknown(re.search(r"^\s+build commit time: (.*)", text, flags=re.MULTILINE)),
        "build_hash": re_group_or_unknown(re.search(r"^\s+build hash: (.*)", text, flags=re.MULTILINE)),
    }

    if not (set(values.values()) - {unknown_string}):
        # No valid build info could be found.
        print("Thalia Sculpt did not provide any build information. Thalia Sculpt may be corrupt or blocked from running.")
        print("Please try reinstalling Thalia Sculpt and double check your anti-virus isn't blocking it from running.")
        return ""

    broken_version = (
        "{version:s}, branch: {branch:s}, commit date: {commit_date:s} {commit_time:s}, hash `{build_hash:s}`".format(
            **values,
        )
    )

    body = (
        "**System Information**\n"
        f"Operating system: {os_info}\n"
        "Graphics card: <please fill in>\n\n"
        "**Thalia Sculpt Version**\n"
        f"Broken: {broken_version}\n"
    )

    return "https://github.com/DaschiSculpt/thalia/issues/new?{:s}".format(
        urllib.parse.urlencode({"body": body})
    )


def main() -> int:
    import webbrowser

    if not (url := url_from_blender()):
        return 1

    webbrowser.open(url)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
