"""
Satellite imagery fetching module.

Providers:
- ESRI World Imagery
- Google Maps
- Mapbox
- OpenStreetMap

The ESRI implementation:
- Uses cached World Imagery tiles
- Rejects "Map data not yet available" tiles
- Tries multiple zoom levels
- Downloads a 5x5 tile grid
- Returns a NumPy array compatible with app.py
"""

import io
import math
import os
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np
import requests
from PIL import Image


class SatelliteProvider(Enum):
    ESRI = "esri"
    GOOGLE_MAPS = "google_maps"
    MAPBOX = "mapbox"
    OPENSTREETMAP = "openstreetmap"
    PLANET = "planet"


class SatelliteImageFetcher:
    """Fetch satellite/map imagery from supported providers."""

    def __init__(
        self,
        provider: SatelliteProvider = SatelliteProvider.ESRI,
        api_key: Optional[str] = None
    ):
        self.provider = provider
        self.api_key = api_key

        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 "
                "(Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 "
                "(KHTML, like Gecko) "
                "Chrome/153.0 Safari/537.36"
            )
        })

    # ============================================================
    # MAIN FETCH METHOD
    # ============================================================

    def fetch_image(
        self,
        lat: float,
        lon: float,
        zoom: int = 19,
        width: int = 1024,
        height: int = 1024
    ) -> Tuple[np.ndarray, Dict]:

        if self.provider == SatelliteProvider.ESRI:

            return self._fetch_esri(
                lat=lat,
                lon=lon,
                zoom=zoom,
                width=width,
                height=height
            )

        elif self.provider == SatelliteProvider.GOOGLE_MAPS:

            return self._fetch_google_maps(
                lat=lat,
                lon=lon,
                zoom=zoom,
                width=width,
                height=height
            )

        elif self.provider == SatelliteProvider.MAPBOX:

            return self._fetch_mapbox(
                lat=lat,
                lon=lon,
                zoom=zoom,
                width=width,
                height=height
            )

        elif self.provider == SatelliteProvider.OPENSTREETMAP:

            return self._fetch_openstreetmap(
                lat=lat,
                lon=lon,
                zoom=zoom,
                width=width,
                height=height
            )

        else:

            raise ValueError(
                f"Unsupported satellite provider: {self.provider}"
            )

    # ============================================================
    # LAT/LON -> TILE COORDINATES
    # ============================================================

    def _latlon_to_tile(
        self,
        lat: float,
        lon: float,
        zoom: int
    ) -> Tuple[int, int]:

        lat = max(
            -85.05112878,
            min(85.05112878, lat)
        )

        lat_rad = math.radians(lat)

        n = 2 ** zoom

        x = int(
            (lon + 180.0)
            / 360.0
            * n
        )

        y = int(
            (
                1.0
                - math.asinh(
                    math.tan(lat_rad)
                ) / math.pi
            )
            / 2.0
            * n
        )

        return x, y

    # ============================================================
    # VALIDATE ESRI TILE
    # ============================================================

    def _tile_is_valid(
        self,
        image_bytes: bytes
    ) -> bool:

        """
        Check whether an ESRI tile contains actual imagery.

        ESRI can return HTTP 200 with a placeholder image:
        "Map data not yet available".
        """

        # --------------------------------------------------------
        # Check raw response
        # --------------------------------------------------------

        raw = image_bytes.lower()

        if b"map data not yet available" in raw:
            return False

        # Very small responses are usually errors.
        if len(image_bytes) < 1000:
            return False

        # --------------------------------------------------------
        # Decode image
        # --------------------------------------------------------

        try:

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            image_array = np.asarray(image)

        except Exception:

            return False

        # --------------------------------------------------------
        # Check dimensions
        # --------------------------------------------------------

        if image_array.size == 0:
            return False

        img_height, img_width = image_array.shape[:2]

        if img_width < 100 or img_height < 100:
            return False

        # --------------------------------------------------------
        # Check image variation
        # --------------------------------------------------------

        std = float(
            image_array.std()
        )

        if std < 8:
            return False

        # --------------------------------------------------------
        # Detect gray placeholder
        # --------------------------------------------------------

        r = image_array[:, :, 0].astype(np.float32)
        g = image_array[:, :, 1].astype(np.float32)
        b = image_array[:, :, 2].astype(np.float32)

        rg = float(
            np.mean(np.abs(r - g))
        )

        gb = float(
            np.mean(np.abs(g - b))
        )

        rb = float(
            np.mean(np.abs(r - b))
        )

        channel_difference = (
            rg + gb + rb
        ) / 3.0

        if (
            std < 20
            and channel_difference < 2
        ):
            return False

        return True

    # ============================================================
    # DOWNLOAD ONE ESRI TILE
    # ============================================================

    def _download_esri_tile(
        self,
        x: int,
        y: int,
        zoom: int
    ) -> Optional[Image.Image]:

        url = (
            "https://services.arcgisonline.com/"
            "ArcGIS/rest/services/"
            "World_Imagery/"
            f"MapServer/tile/{zoom}/{y}/{x}"
        )

        try:

            response = self.session.get(
                url,
                timeout=30
            )

            if response.status_code != 200:

                return None

            if not self._tile_is_valid(
                response.content
            ):

                return None

            image = Image.open(
                io.BytesIO(
                    response.content
                )
            ).convert("RGB")

            return image

        except Exception as exc:

            print(
                f"Tile download failed "
                f"({zoom}/{y}/{x}): {exc}"
            )

            return None

    # ============================================================
    # ESRI WORLD IMAGERY
    # ============================================================

    def _fetch_esri(
        self,
        lat: float,
        lon: float,
        zoom: int,
        width: int,
        height: int
    ) -> Tuple[np.ndarray, Dict]:

        """
        Fetch ESRI World Imagery around a coordinate.

        A 5x5 tile grid is used so a 1024x1024 image can be
        cropped safely without black borders.
        """

        # Try highest detail first.
        zoom_levels = [
            20,
            19,
            18,
            17,
            16,
            15
        ]

        for current_zoom in zoom_levels:

            print(
                f"Trying ESRI imagery at zoom "
                f"{current_zoom}..."
            )

            # ----------------------------------------------------
            # Find center tile
            # ----------------------------------------------------

            center_x, center_y = (
                self._latlon_to_tile(
                    lat,
                    lon,
                    current_zoom
                )
            )

            tiles = {}

            valid_count = 0

            # ----------------------------------------------------
            # Download 5x5 grid
            #
            # Coordinates:
            #
            # (-2,-2) ... (2,-2)
            # (-2,-1) ... (2,-1)
            # (-2, 0) ... (2, 0)
            # (-2, 1) ... (2, 1)
            # (-2, 2) ... (2,2)
            # ----------------------------------------------------

            for dy in range(-2, 3):

                for dx in range(-2, 3):

                    tile_x = (
                        center_x + dx
                    )

                    tile_y = (
                        center_y + dy
                    )

                    tile = self._download_esri_tile(
                        tile_x,
                        tile_y,
                        current_zoom
                    )

                    if tile is not None:

                        tiles[(dx, dy)] = tile

                        valid_count += 1

            print(
                f"Valid ESRI tiles at zoom "
                f"{current_zoom}: "
                f"{valid_count}/25"
            )

            # ----------------------------------------------------
            # Center tile must exist
            # ----------------------------------------------------

            if (0, 0) not in tiles:

                print(
                    "Center ESRI tile is unavailable "
                    f"at zoom {current_zoom}"
                )

                continue

            # ----------------------------------------------------
            # Need enough surrounding imagery
            # ----------------------------------------------------

            if valid_count < 13:

                print(
                    "Not enough valid ESRI tiles "
                    f"at zoom {current_zoom}"
                )

                continue

            # ----------------------------------------------------
            # Create 1280 x 1280 canvas
            #
            # 5 tiles * 256 = 1280
            # ----------------------------------------------------

            tile_size = 256

            canvas_size = (
                tile_size * 5
            )

            canvas = Image.new(
                "RGB",
                (
                    canvas_size,
                    canvas_size
                ),
                (128, 128, 128)
            )

            # ----------------------------------------------------
            # Paste tiles
            # ----------------------------------------------------

            for (dx, dy), tile in tiles.items():

                canvas_x = (
                    (dx + 2)
                    * tile_size
                )

                canvas_y = (
                    (dy + 2)
                    * tile_size
                )

                canvas.paste(
                    tile,
                    (
                        canvas_x,
                        canvas_y
                    )
                )

            # ----------------------------------------------------
            # Calculate exact coordinate pixel
            # ----------------------------------------------------

            lat_clamped = max(
                -85.05112878,
                min(85.05112878, lat)
            )

            lat_rad = math.radians(
                lat_clamped
            )

            n = 2 ** current_zoom

            exact_tile_x = (
                (lon + 180.0)
                / 360.0
                * n
            )

            exact_tile_y = (
                (
                    1.0
                    - math.asinh(
                        math.tan(lat_rad)
                    ) / math.pi
                )
                / 2.0
                * n
            )

            # ----------------------------------------------------
            # Convert coordinate to pixel position
            # ----------------------------------------------------

            pixel_x = int(
                (
                    exact_tile_x
                    - center_x
                    + 2
                )
                * tile_size
            )

            pixel_y = int(
                (
                    exact_tile_y
                    - center_y
                    + 2
                )
                * tile_size
            )

            # ----------------------------------------------------
            # Crop requested image
            # ----------------------------------------------------

            left = (
                pixel_x
                - width // 2
            )

            top = (
                pixel_y
                - height // 2
            )

            # Make sure crop fits inside canvas.
            left = max(
                0,
                min(
                    left,
                    canvas.width - width
                )
            )

            top = max(
                0,
                min(
                    top,
                    canvas.height - height
                )
            )

            right = (
                left + width
            )

            bottom = (
                top + height
            )

            result = canvas.crop(
                (
                    left,
                    top,
                    right,
                    bottom
                )
            )

            # ----------------------------------------------------
            # Final image validation
            # ----------------------------------------------------

            result_array = np.asarray(
                result
            )

            result_std = float(
                result_array.std()
            )

            if result_std < 8:

                print(
                    "Resulting image is too uniform. "
                    "Trying another zoom..."
                )

                continue

            # ----------------------------------------------------
            # SUCCESS
            # ----------------------------------------------------

            print(
                "[*] Valid ESRI satellite imagery "
                f"found at zoom {current_zoom}"
            )

            metadata = {
                "provider": "esri",
                "zoom": current_zoom,
                "center_lat": lat,
                "center_lon": lon,
                "width": width,
                "height": height,
                "valid_tiles": valid_count,
                "source": "ArcGIS World Imagery"
            }

            # IMPORTANT:
            # Return NumPy array because app.py uses:
            #
            # Image.fromarray(img_array)
            #
            return np.asarray(
                result
            ), metadata

        # --------------------------------------------------------
        # No imagery found
        # --------------------------------------------------------

        raise RuntimeError(
            "ESRI World Imagery is unavailable "
            "at this coordinate for the tested "
            "zoom levels."
        )

    # ============================================================
    # GOOGLE MAPS
    # ============================================================

    def _fetch_google_maps(
        self,
        lat: float,
        lon: float,
        zoom: int,
        width: int,
        height: int
    ) -> Tuple[np.ndarray, Dict]:

        if not self.api_key:

            raise RuntimeError(
                "Google Maps API key is required."
            )

        url = (
            "https://maps.googleapis.com/"
            "maps/api/staticmap"
        )

        params = {
            "center": f"{lat},{lon}",
            "zoom": zoom,
            "size": f"{width}x{height}",
            "maptype": "satellite",
            "key": self.api_key
        }

        response = self.session.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        image = Image.open(
            io.BytesIO(
                response.content
            )
        ).convert("RGB")

        image_array = np.asarray(
            image
        )

        metadata = {
            "provider": "google_maps",
            "zoom": zoom,
            "center_lat": lat,
            "center_lon": lon,
            "width": width,
            "height": height
        }

        return image_array, metadata

    # ============================================================
    # MAPBOX
    # ============================================================

    def _fetch_mapbox(
        self,
        lat: float,
        lon: float,
        zoom: int,
        width: int,
        height: int
    ) -> Tuple[np.ndarray, Dict]:

        if not self.api_key:

            raise RuntimeError(
                "Mapbox API key is required."
            )

        url = (
            "https://api.mapbox.com/styles/v1/"
            "mapbox/satellite-v9/static/"
            f"{lon},{lat},{zoom}/"
            f"{width}x{height}"
        )

        params = {
            "access_token": self.api_key
        }

        response = self.session.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        image = Image.open(
            io.BytesIO(
                response.content
            )
        ).convert("RGB")

        image_array = np.asarray(
            image
        )

        metadata = {
            "provider": "mapbox",
            "zoom": zoom,
            "center_lat": lat,
            "center_lon": lon,
            "width": width,
            "height": height
        }

        return image_array, metadata

    # ============================================================
    # OPENSTREETMAP
    # ============================================================

    def _fetch_openstreetmap(
        self,
        lat: float,
        lon: float,
        zoom: int,
        width: int,
        height: int
    ) -> Tuple[np.ndarray, Dict]:

        x, y = self._latlon_to_tile(
            lat,
            lon,
            zoom
        )

        url = (
            "https://tile.openstreetmap.org/"
            f"{zoom}/{x}/{y}.png"
        )

        response = self.session.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        image = Image.open(
            io.BytesIO(
                response.content
            )
        ).convert("RGB")

        image = image.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(
            image
        )

        metadata = {
            "provider": "openstreetmap",
            "zoom": zoom,
            "center_lat": lat,
            "center_lon": lon,
            "width": width,
            "height": height
        }

        return image_array, metadata


# ================================================================
# FACTORY
# ================================================================

def create_satellite_fetcher(
    provider: str = "esri",
    api_key: Optional[str] = None
) -> SatelliteImageFetcher:

    provider = provider.lower().strip()

    provider_map = {
        "esri": SatelliteProvider.ESRI,
        "google": SatelliteProvider.GOOGLE_MAPS,
        "google_maps": SatelliteProvider.GOOGLE_MAPS,
        "mapbox": SatelliteProvider.MAPBOX,
        "osm": SatelliteProvider.OPENSTREETMAP,
        "openstreetmap": SatelliteProvider.OPENSTREETMAP,
        "planet": SatelliteProvider.PLANET
    }

    if provider not in provider_map:

        raise ValueError(
            f"Unknown satellite provider: {provider}"
        )

    return SatelliteImageFetcher(
        provider=provider_map[provider],
        api_key=api_key
    )