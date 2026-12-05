# Copyright 2026 Mifsopo. All Rights Reserved.
"""Host-side Blender work that leaves this machine: render offload to the person's own render seats (render.py).

Nothing here opens the add-on's socket to anything but this machine: the add-on is asked over its usual local socket,
and a render seat is reached with ssh and scp, using the person's own key, from this process.
"""
