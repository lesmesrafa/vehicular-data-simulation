"""From the metres of a road network to latitude and longitude."""

import math
from dataclasses import dataclass

EARTH_RADIUS_M = 6_378_137.0


@dataclass(frozen=True, slots=True)
class LocalOrigin:
    """The point of the Earth where a network without a map projection has its x = y = 0.

    Good for a few kilometres around the origin: the ground is taken as flat.
    """

    latitude: float
    longitude: float

    def to_geo(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Latitude and longitude of a point x metres east and y metres north of the origin."""
        latitude = self.latitude + math.degrees(y_m / EARTH_RADIUS_M)
        east_radius = EARTH_RADIUS_M * math.cos(math.radians(self.latitude))
        return latitude, self.longitude + math.degrees(x_m / east_radius)
