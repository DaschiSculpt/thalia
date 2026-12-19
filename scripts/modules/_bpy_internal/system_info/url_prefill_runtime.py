# SPDX-FileCopyrightText: 2019-2023 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Keep the information collected in this script synchronized with `startup.py`.

__all__ = (
    "url_from_blender",
)


def url_from_blender():
    import bpy
    import gpu
    import struct
    import platform
    import urllib.parse

    os_info = "{:s} {:d} Bits".format(
        platform.platform(),
        struct.calcsize("P") * 8,
    )

    # Windowing Environment (include when dynamically selectable).
    # This lets us know if WAYLAND/X11 is in use.
    from _bpy import _ghost_backend
    ghost_backend = _ghost_backend()
    if ghost_backend not in {'NONE', 'DEFAULT'}:
        os_info += (", {:s} UI".format(ghost_backend))
    del _ghost_backend, ghost_backend

    gpu_info = "{:s} {:s} {:s}".format(
        gpu.platform.renderer_get(),
        gpu.platform.vendor_get(),
        gpu.platform.version_get(),
    )

    gpu_backend = gpu.platform.backend_type_get()
    if gpu_backend not in {'NONE', 'UNKNOWN', 'METAL'}:
        gpu_info += (" {:s} Backend".format(gpu_backend.title()))

    broken_version = "{:s}, branch: {:s}, commit date: {:s} {:s}, hash: `{:s}`".format(
        bpy.app.version_string,
        bpy.app.build_branch.decode('utf-8', 'replace'),
        bpy.app.build_commit_date.decode('utf-8', 'replace'),
        bpy.app.build_commit_time.decode('utf-8', 'replace'),
        bpy.app.build_hash.decode('ascii'),
    )

    body = (
        "**System Information**\n"
        f"Operating system: {os_info}\n"
        f"Graphics card: {gpu_info}\n\n"
        "**Thalia Sculpt Version**\n"
        f"Broken: {broken_version}\n"
    )

    query_str = urllib.parse.urlencode({"body": body})
    return "https://github.com/DaschiSculpt/thalia/issues/new?" + query_str
