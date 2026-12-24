"""Small local-tangent helpers. Not a geodesic library; adequate for a 1v1 slice."""

from __future__ import annotations

import math

_EARTH_RADIUS_M = 6_371_000.0
_M_PER_DEG_LAT = 111_320.0


def _m_per_deg_lon(latitude_deg: float) -> float:
    return _M_PER_DEG_LAT * max(0.05, math.cos(math.radians(latitude_deg)))


def offset_m(latitude_deg: float, longitude_deg: float, east_m: float, north_m: float) -> tuple[float, float]:
    lat = latitude_deg + north_m / _M_PER_DEG_LAT
    lon = longitude_deg + east_m / _m_per_deg_lon(latitude_deg)
    return lat, lon


def local_offset_m(
    origin_lat: float, origin_lon: float, latitude_deg: float, longitude_deg: float
) -> tuple[float, float]:
    east = (longitude_deg - origin_lon) * _m_per_deg_lon(origin_lat)
    north = (latitude_deg - origin_lat) * _M_PER_DEG_LAT
    return east, north


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    east, north = local_offset_m(lat1, lon1, lat2, lon2)
    return math.hypot(east, north)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    east, north = local_offset_m(lat1, lon1, lat2, lon2)
    return (math.degrees(math.atan2(east, north)) + 360.0) % 360.0


def velocity_east_north(heading_deg: float, speed_mps: float) -> tuple[float, float]:
    radians = math.radians(heading_deg)
    return speed_mps * math.sin(radians), speed_mps * math.cos(radians)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance for tests where the local approximation is not enough."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * _EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1 - a))
