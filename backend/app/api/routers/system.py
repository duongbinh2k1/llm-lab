from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import System
from app.domain.views import GpuStatsView, HealthView, SystemView

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthView)
def health(system: System) -> HealthView:
    return system.health()


@router.get("/system", response_model=SystemView)
def machine(system: System) -> SystemView:
    return system.system()


@router.get("/system/gpu", response_model=GpuStatsView)
def gpu_stats(system: System) -> GpuStatsView:
    return system.gpu_stats()
