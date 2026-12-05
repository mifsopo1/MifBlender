# Copyright 2026 Mifsopo. All Rights Reserved.
"""Every adapter, by its MIF_GEN3D_PROVIDERS name."""
from . import fal, hunyuan, meshy, rodin, sloyd, stability, tripo

ADAPTERS = {p.name: p for p in (meshy.PROVIDER, stability.PROVIDER, tripo.PROVIDER, fal.PROVIDER, hunyuan.PROVIDER,
                                rodin.PROVIDER, sloyd.PROVIDER)}
