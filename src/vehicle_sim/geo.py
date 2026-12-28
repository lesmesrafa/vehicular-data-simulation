"""From the metres of a road network to latitude and longitude."""

import math
from dataclasses import dataclass

# The WGS84 ellipsoid, the one of GPS.
EQUATOR_RADIUS_M = 6_378_137.0
FLATNESS = 0.00669437999  # its eccentricity squared


@dataclass(frozen=True, slots=True)
class LocalOrigin:
    """The point of the Earth where a network without a map projection has its x = y = 0.

    Good for a few kilometres around the origin: the ground is taken as flat.
    """

    latitude: float
    longitude: float

    def _metres_per_degree(self) -> tuple[float, float]:
        """East and north."""
        sine = math.sin(math.radians(self.latitude))
        root = math.sqrt(1.0 - FLATNESS * sine**2)
        north = math.radians(EQUATOR_RADIUS_M * (1.0 - FLATNESS) / root**3)
        east = math.radians(EQUATOR_RADIUS_M / root) * math.cos(math.radians(self.latitude))
        return east, north

    def to_geo(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Latitude and longitude of a point x metres east and y metres north of the origin."""
        east, north = self._metres_per_degree()
        return self.latitude + y_m / north, self.longitude + x_m / east

    def to_local(self, latitude: float, longitude: float) -> tuple[float, float]:
        """The opposite: metres east and north of the origin."""
        east, north = self._metres_per_degree()
        return (longitude - self.longitude) * east, (latitude - self.latitude) * north
