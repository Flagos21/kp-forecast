"""Translate a Kp value into where in New Zealand an aurora australis may be visible.

These thresholds are a rule of thumb, not a guarantee: visibility also needs dark,
clear skies and a view to the south.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AuroraLevel:
    min_kp: float
    code: str
    region: str


LEVELS = (
    AuroraLevel(
        8.0, "north_island", "Possible across much of the country, including the North Island"
    ),
    AuroraLevel(
        7.0, "central_nz", "Likely in the South Island, possible in the lower North Island"
    ),
    AuroraLevel(6.0, "south_island", "Likely in Otago and Canterbury, possible further north"),
    AuroraLevel(
        5.0, "deep_south", "Possible in Southland and Stewart Island with a clear southern view"
    ),
)
QUIET = AuroraLevel(0.0, "unlikely", "Unlikely to be visible from New Zealand")


def aurora_level(kp: float) -> AuroraLevel:
    for level in LEVELS:
        if kp >= level.min_kp:
            return level
    return QUIET
