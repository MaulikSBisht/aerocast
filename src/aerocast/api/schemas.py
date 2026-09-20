"""Pydantic request and response models. No bare dict crosses an API boundary."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Liveness payload. Reports process facts only, never dependency state."""

    model_config = ConfigDict(frozen=True)

    status: str = Field(description="Always 'ok'; a failing process cannot answer.")
    service: str = Field(description="Service name.")
    version: str = Field(description="Deployed application version.")
    environment: str = Field(description="Deployment environment name.")
