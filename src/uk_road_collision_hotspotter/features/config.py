import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_DURATION_PATTERN = re.compile(r"[1-9]\d*(?:d|w|mo|y)")


class FeatureConfig(BaseModel):
    """Shared config between all feature extraction stages."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    h3_resolution: int = Field(ge=0, le=15)
    prediction_period: str
    history_windows: list[str] = Field(min_length=1)
    minimum_exposure: float = Field(gt=0)

    @field_validator("prediction_period", "history_windows")
    @classmethod
    def validate_durations(cls, value: str | list[str]) -> str | list[str]:
        """Ensure all durations match the expected pattern (e.g., 6mo, 12mo, 1y)"""
        durations = [value] if isinstance(value, str) else value
        invalid = [duration for duration in durations if not _DURATION_PATTERN.fullmatch(duration)]
        if invalid:
            allowed = "positive integer followed by d, w, mo, or y"
            raise ValueError(f"Invalid duration(s) {invalid}; expected {allowed}")

        if isinstance(value, list) and len(value) != len(set(value)):
            raise ValueError("history_windows must not contain duplicate durations")
        return value


def load_config(path: str | Path) -> FeatureConfig:
    """Load and validate feature configuration from a YAML file."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Feature configuration must be a YAML mapping")
    return FeatureConfig(**data)
