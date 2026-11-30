# Copyright 2026 Mifsopo. All Rights Reserved.
"""Every adapter, by its MIF_GEN3D_PROVIDERS name."""
from . import meshy, stability, tripo

ADAPTERS = {p.name: p for p in (meshy.PROVIDER, stability.PROVIDER, tripo.PROVIDER)}
