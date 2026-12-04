"""Reproducible sea-only position measurements, sharing each hourly file read."""
from datetime import timedelta
import hashlib
import math

import numpy as np
from pyproj import Geod

GEOD = Geod(ellps="WGS84")
_grid_cache = {}
REQUIRED = {"ocean_time", "lat_rho", "lon_rho", "h", "mask_rho", "zeta", "s_rho", "conc"}


def ranking_key(measurement):
    return (measurement["signal_mean_particles"], -measurement["distance_m"])


def grid_for(extractor, source, hour):
    key = (source, hour)
    if key not in _grid_cache:
        with extractor.open_history(extractor.archive_location(source, hour)) as history:
            missing = {"ocean_time", "lat_rho", "lon_rho", "h", "mask_rho", "zeta"}.difference(history.variables)
            if missing:
                raise ValueError(f"Sampling-hour history missing variables: {sorted(missing)}")
            lat, lon, bottom, mask = [extractor.numeric(history[n][:]) for n in ("lat_rho", "lon_rho", "h", "mask_rho")]
            surface = extractor.numeric(history["zeta"][0])
            wet = np.isfinite(surface) & (np.abs(surface) < 1e30) & np.isfinite(bottom) & (bottom + surface > 0)
            if np.any(mask == 1):
                wet &= mask == 1
            # Match extraction's exact-hour requirement before proposing positions.
            extractor.date2index(hour.replace(tzinfo=None), history["ocean_time"], select="exact")
        _grid_cache.clear()
        _grid_cache[key] = (lat, lon, bottom, wet)
    return _grid_cache[key]


def positions(extractor, source, sample, count, radius):
    hour = extractor.sampling_hour(sample["DATE_TIME"])
    lat, lon, bottom, wet = grid_for(extractor, source, hour)
    latitude, longitude = float(sample["LATITUDE"]), float(sample["LONGITUDE"])
    # Local candidates include a generous grid-cell margin. Nearest cell is
    # selected before testing sea validity; land proposals are rejected.
    local = (np.abs(lat - latitude) < (radius + 5000) / 100000)
    local &= np.abs(lon - longitude) < (radius + 5000) / (100000 * max(0.01, math.cos(math.radians(latitude))))
    indices = np.flatnonzero(local)
    if not indices.size:
        raise ValueError("No model cells near sampling position")
    lat_local, lon_local = lat.ravel()[indices], lon.ravel()[indices]
    seed = int.from_bytes(hashlib.sha256(f"{sample['ID']}|{sample['DATE_TIME']}|{latitude}|{longitude}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    result = []
    attempts = 0
    while len(result) < count and attempts < max(10000, count * 1000):
        if attempts == 0:
            x, y = longitude, latitude
        else:
            x, y, _ = GEOD.fwd(longitude, latitude, float(rng.uniform(0, 360)), radius * math.sqrt(float(rng.random())))
        attempts += 1
        # Haversine agrees with nearest_rho_cell used by the profile extractor.
        phi, target = np.deg2rad(lat_local), math.radians(y)
        distance = np.sin((phi - target) / 2)**2 + np.cos(phi) * math.cos(target) * np.sin(np.deg2rad(lon_local - x) / 2)**2
        cell = tuple(map(int, np.unravel_index(indices[np.argmin(distance)], lat.shape)))
        if not wet[cell]:
            continue
        separation = float(GEOD.inv(longitude, latitude, x, y)[2])
        result.append({"latitude": y, "longitude": x, "distance_m": separation,
                       "cell": list(cell), "cell_latitude": float(lat[cell]),
                       "cell_longitude": float(lon[cell]), "seafloor_depth": float(bottom[cell])})
    if len(result) != count:
        raise ValueError(f"Could only find {len(result)}/{count} sea measurements in {attempts} attempts")
    return result, seed, attempts


def measure(extractor, source, sample, hours, max_depth, vertical, temporal, integers, count, radius):
    candidates, seed, attempts = positions(extractor, source, sample, count, radius)
    t0 = extractor.sampling_hour(sample["DATE_TIME"])
    depths = np.arange(max_depth + 1)
    unique = {tuple(c["cell"]): c for c in candidates}
    data = {cell: {"particles": np.full((len(depths), hours), np.nan),
                   "water": np.full(hours, np.nan), "totals": np.full(hours, np.nan),
                   "missing": [], "unavailable": [], "read": 0}
            for cell in unique}
    for column in range(hours):
        hour = t0 - timedelta(hours=column)
        location = extractor.archive_location(source, hour)
        try:
            with extractor.open_history(location) as history:
                missing = REQUIRED.difference(history.variables)
                if missing:
                    raise ValueError(f"History missing variables: {sorted(missing)}")
                for cell, candidate in unique.items():
                    record = data[cell]
                    try:
                        if not (np.isclose(float(history["lat_rho"][cell]), candidate["cell_latitude"], atol=1e-9, rtol=0)
                                and np.isclose(float(history["lon_rho"][cell]), candidate["cell_longitude"], atol=1e-9, rtol=0)):
                            raise ValueError("History grid changed at measurement cell")
                        profile, water, total = extractor.hourly_profile(
                            history, hour, cell, depths, candidate["seafloor_depth"], vertical)
                        if not np.isfinite(water) or not np.isfinite(profile).any():
                            raise ValueError("Measurement cell is dry or has no valid particle data")
                        record["particles"][:, column], record["water"][column], record["totals"][column] = profile, water, total
                        record["read"] += 1
                    except (OSError, KeyError, IndexError, RuntimeError, ValueError) as exc:
                        if not temporal:
                            raise
                        record["missing"].append(column)
                        record["unavailable"].append({"column": column, "hour": hour.isoformat(), "reason": str(exc)})
        except (OSError, KeyError, IndexError, RuntimeError, ValueError) as exc:
            if not temporal:
                raise ValueError(f"{hour.isoformat()} ({location}): {exc}") from exc
            for record in data.values():
                if column not in record["missing"]:
                    record["missing"].append(column)
                    record["unavailable"].append({"column": column, "hour": hour.isoformat(), "reason": str(exc)})
    for record in data.values():
        if not record["read"]:
            raise ValueError("No valid history for measurement")
        if temporal:
            extractor.interpolate_time(record["particles"], record["totals"], record["missing"])
        if integers:
            record["particles"] = extractor.integer_particles(record["particles"])
            record["totals"] = np.array([extractor.integer_total(v) if np.isfinite(v) else np.nan for v in record["totals"]])
        totals = np.nansum(record["particles"], axis=0)
        totals[~np.isfinite(record["particles"]).any(axis=0)] = np.nan
        record["depth_totals"] = totals
        record["signal"] = float(np.nanmean(totals))
    for candidate in candidates:
        candidate_record = data[tuple(candidate["cell"])]
        candidate["signal_mean_particles"] = candidate_record["signal"]
        candidate["observed_hours"] = candidate_record["read"]
        candidate["hours_with_signal"] = int(np.isfinite(candidate_record["depth_totals"]).sum())
    selected_index = max(range(len(candidates)), key=lambda i: ranking_key(candidates[i]))
    selected = candidates[selected_index]
    record = data[tuple(selected["cell"])]
    profile = {key: sample.get(key) for key in ("ID", "DATE_TIME", "MPN", "MATRIX_ID", "PARAMETER_ID", "AREA_ID", "AREA_NAME")}
    profile.update({"depth_reference": "WaCoMM h at selected measurement sampling hour",
                    "SEAFLOOR_DEPTH": selected["seafloor_depth"],
                    "LATITUDE": selected["latitude"], "LONGITUDE": selected["longitude"],
                    "original_position": {"latitude": float(sample["LATITUDE"]), "longitude": float(sample["LONGITUDE"]),
                                          "seafloor_depth": float(sample["SEAFLOOR_DEPTH"])},
                    "position_measurements": {"number_of_samples": count, "range_m": radius, "seed": seed,
                                              "attempts": attempts, "selected_index": selected_index,
                                              "selection": "maximum mean 0-max_depth hourly particle total; nearest position breaks ties",
                                              "candidates": candidates},
                    "archive_quality": {"observed_hours": record["read"], "unavailable_hours": record["unavailable"],
                                        "interpolated_columns": [i for i in record["missing"] if np.isfinite(record["depth_totals"][i])],
                                        "unfilled_columns": [i for i in range(hours) if not np.isfinite(record["depth_totals"][i])]},
                    "particles": extractor.particle_list(record["particles"], integers),
                    "model_water_depth": extractor.particle_list(record["water"], False),
                    "mask": np.any(depths[:, None] <= record["water"][None, :], axis=1).astype(int).tolist(),
                    "particle_totals": {"water_column": extractor.particle_list(record["totals"], integers),
                                        "depth_range": extractor.particle_list(record["depth_totals"], integers)}})
    plotted_sample = dict(sample, LATITUDE=selected["latitude"], LONGITUDE=selected["longitude"])
    return profile, plotted_sample
