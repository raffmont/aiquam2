#!/usr/bin/env python3
"""Extract a sample's hourly concentration profile from WACOMM d03 history.

Dependencies: netCDF4, numpy, openpyxl, and matplotlib when plotting. HTTP
byte-range reads use a netCDF-C build with byte-range support. Other builds
download one file at a time.
"""

import argparse
import json
import math
import re
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import url2pathname, urlopen

import numpy as np
from netCDF4 import Dataset, date2index
from openpyxl import load_workbook
from sample_output import default_output_stem

DEFAULT_WORKBOOK = (
    Path(__file__).resolve().parents[1]
    / "data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.xlsx"
)
DEFAULT_AREAS = Path(__file__).resolve().parents[1] / "data/banchi.geojson"
SAMPLE_KEY = ("ID", "MATRIX_ID", "PARAMETER_ID")
HISTORY_SUFFIX = re.compile(
    r"(?:YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00|\d{4}/\d{2}/\d{2}/wcm3_d03_\d{8}Z\d{2}00)\.nc$"
)
COLOR_TICKS = (0, 8, 18, 139, 297, 565, 1814, 4043, 22343, 46000)
# Read bottom-to-top from the supplied reference colorbar.
PARTICLE_COLORS = (
    "#c9f0ff",
    "#adddf4",
    "#8cc8ec",
    "#6db4de",
    "#509fd7",
    "#2882ce",
    "#005ac8",
    "#006eb5",
    "#0182a1",
    "#00968b",
    "#00a978",
    "#00b965",
    "#01c44e",
    "#00c83c",
    "#29d22f",
    "#51dc29",
    "#77e11b",
    "#a0e614",
    "#c0ea0c",
    "#dcee06",
    "#fff000",
    "#fedc00",
    "#fec900",
    "#ffb400",
    "#fea002",
    "#ff8b00",
    "#fe7800",
    "#ff6400",
    "#f15a15",
    "#dc4623",
    "#c83223",
    "#bd1d29",
    "#b40a27",
    "#ab0035",
    "#a10038",
    "#b10229",
)


def sample_labels(workbook, sample):
    labels = {"MATRIX": sample["MATRIX_ID"], "PARAMETER": sample["PARAMETER_ID"]}
    if "Codebook" not in workbook.sheetnames:
        return labels

    rows = iter(workbook["Codebook"].values)
    columns = ("MATRIX_ID", "SOURCE MATRIX", "PARAMETER_ID", "SOURCE PARAMETER")
    for row in rows:
        if all(column in row for column in columns):
            matrix_id, matrix_name, parameter_id, parameter_name = map(
                row.index, columns
            )
            break
    else:
        return labels
    for row in rows:
        if row[matrix_id] == sample["MATRIX_ID"] and row[matrix_name]:
            labels["MATRIX"] = row[matrix_name]
        if row[parameter_id] == sample["PARAMETER_ID"] and row[parameter_name]:
            labels["PARAMETER"] = row[parameter_name]
    return labels


def area_name(sample):
    if sample.get("AREA_NAME") or not sample.get("AREA_ID"):
        return sample.get("AREA_NAME")
    if not DEFAULT_AREAS.is_file():
        return None
    areas = json.loads(DEFAULT_AREAS.read_text(encoding="utf-8"))
    for feature in areas["features"]:
        properties = feature["properties"]
        if str(properties["CODICE"]) == str(sample["AREA_ID"]):
            return properties["DENOMINAZI"]
    return None


def find_sample(workbook_path, key, include_labels=False):
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        rows = iter(workbook["Samples"].values)
        headers = next(rows, ())
        mpn = "MPN" if "MPN" in headers else "NPM"
        required = {
            *SAMPLE_KEY,
            "DATE_TIME",
            "LATITUDE",
            "LONGITUDE",
            "SEAFLOOR_DEPTH",
            mpn,
        }
        if missing := required.difference(headers):
            raise ValueError(
                f"{workbook_path}: missing Samples columns {', '.join(sorted(missing))}"
            )
        key_columns = [headers.index(name) for name in SAMPLE_KEY]
        sample = None
        for row in rows:
            if tuple(row[index] for index in key_columns) == key:
                if sample is not None:
                    raise ValueError(f"Multiple Samples rows match {', '.join(key)}")
                sample = dict(zip(headers, row))
        if sample is None:
            raise ValueError(f"No Samples row matches {', '.join(key)}")
        sample["MPN"] = sample[mpn]
        sample["AREA_NAME"] = area_name(sample)
        if include_labels:
            sample.update(sample_labels(workbook, sample))
        return sample
    finally:
        workbook.close()


def archive_location(source, hour):
    location = urlsplit(source)
    match = HISTORY_SUFFIX.search(location.path)
    if match is None or (match.start() and location.path[match.start() - 1] != "/"):
        raise ValueError(
            "Expected YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00.nc or an example history filename"
        )
    path = location.path[: match.start()] + hour.strftime(
        "%Y/%m/%d/wcm3_d03_%Y%m%dZ%H00.nc"
    )
    if location.scheme in ("http", "https") and location.netloc:
        return location._replace(path=path, fragment="").geturl()
    if location.scheme == "file" and location.netloc in ("", "localhost"):
        return Path(url2pathname(path))
    if not location.scheme and not location.netloc:
        return Path(path)
    raise ValueError("Expected an HTTP(S) URL, local file URI, or local path")


@contextmanager
def open_history(location):
    if isinstance(location, Path):
        with Dataset(location) as source:
            yield source
        return

    try:
        source = Dataset(f"{location}#mode=bytes")
    except OSError:
        with NamedTemporaryFile(suffix=".nc") as download:
            with urlopen(location, timeout=60) as response:
                copyfileobj(response, download)
            download.flush()
            with Dataset(download.name) as source:
                yield source
    else:
        with source:
            yield source


def numeric(values):
    return np.ma.asarray(values, dtype=float).filled(np.nan)


def nearest_rho_cell(source, latitude, longitude):
    lat = np.deg2rad(numeric(source["lat_rho"][:]))
    lon = np.deg2rad(numeric(source["lon_rho"][:]))
    target_lat, target_lon = np.deg2rad([latitude, longitude])
    distance = (
        np.sin((lat - target_lat) / 2) ** 2
        + np.cos(lat) * np.cos(target_lat) * np.sin((lon - target_lon) / 2) ** 2
    )
    return np.unravel_index(np.nanargmin(distance), distance.shape)


def redistribute_particles(levels, counts, water_depth, cutoff, depths, interpolate):
    """Integrate each selected sigma layer's particle count into meter bins."""
    source_edges = np.r_[0, (levels[:-1] + levels[1:]) / 2, water_depth]
    layer_count = np.searchsorted(levels, cutoff, side="right")
    if layer_count == 0:
        return np.zeros(depths.shape)
    if cutoff == 0:
        return counts[:1].copy()

    top = source_edges[:layer_count]
    bottom = np.minimum(source_edges[1 : layer_count + 1], cutoff)
    width = bottom - top
    counts = counts[:layer_count]
    known = np.isfinite(counts)
    if not known.any():
        return np.full(depths.shape, np.nan)
    density = counts / width
    center = (top + bottom) / 2
    slope = np.zeros(layer_count)
    if interpolate and layer_count > 2:
        # Limit the linear slopes to prevent new extrema and negative density.
        # Centering on the clipped layer makes the slope's integral zero there.
        gradient = np.diff(density) / np.diff(center)
        before, after = gradient[:-1], gradient[1:]
        same_sign = np.sign(before) == np.sign(after)
        slope[1:-1] = np.where(
            same_sign,
            np.sign(before) * np.minimum(np.abs(before), np.abs(after)),
            0,
        )
        limit = 2 * density[1:-1] / width[1:-1]
        slope[1:-1] = np.clip(slope[1:-1], -limit, limit)

    # The surface and deepest rows end at the physical bounds of the interval.
    bin_edges = np.r_[0, depths[:-1] + 0.5, cutoff]
    start = np.maximum(bin_edges[:-1, None], top)
    end = np.minimum(bin_edges[1:, None], bottom)
    overlap = np.maximum(0, end - start)
    mean_density = density + slope * ((start + end) / 2 - center)
    profile = (overlap[:, known] * mean_density[:, known]).sum(axis=1)
    unknown_only = (overlap[:, ~known] > 0).any(axis=1) & ~(overlap[:, known] > 0).any(
        axis=1
    )
    profile[unknown_only] = np.nan
    return profile


def hourly_profile(source, hour, cell, depths, seafloor, vertical_interpolate):
    time_index = date2index(
        hour.replace(tzinfo=None), source["ocean_time"], select="exact"
    )
    water = float(numeric(source["mask_rho"][cell]))
    bottom = float(numeric(source["h"][cell]))
    surface = float(numeric(source["zeta"][(time_index, *cell)]))
    water_depth = bottom + surface
    profile = np.full(depths.shape, np.nan)
    # Some legacy files leave mask_rho unwritten. Their wet cells have valid zeta.
    if water == 0 or not np.isfinite(water_depth) or abs(surface) >= 1e30 or water_depth <= 0:
        return profile, np.nan, np.nan

    # WACOMM history uses uniform sigma levels relative to the free surface.
    sigma = numeric(source["s_rho"][:])
    levels = -sigma * water_depth
    order = np.argsort(levels)
    levels = levels[order]
    if (
        not len(levels)
        or not np.isfinite(levels).all()
        or levels[0] < 0
        or levels[-1] > water_depth
        or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError("Invalid WACOMM sigma levels")
    conc = numeric(source["conc"][(time_index, slice(None), *cell)])
    # Some legacy history files contain the sentinel without a _FillValue attribute.
    conc[~np.isfinite(conc) | np.isclose(conc, 1e37) | (conc < 0)] = np.nan
    column_cutoff = min(seafloor, water_depth)
    column_bins = np.arange(int(column_cutoff) + 1)
    water_column = redistribute_particles(
        levels,
        conc[order],
        water_depth,
        column_cutoff,
        column_bins,
        vertical_interpolate,
    )
    water_column_total = (
        np.nansum(water_column) if np.isfinite(water_column).any() else np.nan
    )
    within_water = depths <= water_depth
    profile[within_water] = redistribute_particles(
        levels,
        conc[order],
        water_depth,
        min(float(depths[-1]), water_depth),
        depths[within_water],
        vertical_interpolate,
    )
    return profile, water_depth, water_column_total


def sampling_hour(date_time):
    timestamp = datetime.fromisoformat(date_time)
    if timestamp.tzinfo is None:
        raise ValueError("Sample DATE_TIME must include a UTC offset")
    return timestamp.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def interpolate_time(particles, water_column_totals, missing_hours):
    known = np.flatnonzero(
        np.isfinite(water_column_totals) & np.isfinite(particles).any(axis=0)
    )
    for hour in missing_hours:
        index = np.searchsorted(known, hour)
        if 0 < index < len(known):
            left, right = known[index - 1 : index + 1]
            fraction = (hour - left) / (right - left)
            opening, closing = particles[:, left], particles[:, right]
            available = np.isfinite(opening) | np.isfinite(closing)
            # Use the same two hours and weights for the bins and full-column total.
            particles[available, hour] = (1 - fraction) * np.nan_to_num(
                opening[available]
            ) + fraction * np.nan_to_num(closing[available])
            water_column_totals[hour] = (1 - fraction) * water_column_totals[
                left
            ] + fraction * water_column_totals[right]


def integer_total(value):
    """Require an integer total; only tolerate floating-point summation noise."""
    if not np.isfinite(value) or value < 0 or value > 2**53 - 1:
        raise ValueError(f"Cannot conserve particle total as exact integers: {value}")
    target = round(float(value))
    tolerance = max(1e-9, 8 * math.ulp(float(value)))
    if abs(value - target) > tolerance:
        raise ValueError(f"Fractional particle total {value} cannot be conserved with integer levels")
    return target


def integer_particles(particles):
    """Largest-remainder apportionment, independently conserving each hour.

    Missing levels remain missing. Equal remainders are resolved surface first.
    Apply after time interpolation so fractional interpolated totals are checked.
    """
    result = particles.copy()
    for hour in range(particles.shape[1]):
        wet = np.flatnonzero(np.isfinite(particles[:, hour]))
        if not wet.size:
            continue
        values = particles[wet, hour]
        if np.any(values < 0):
            raise ValueError("Cannot allocate negative particle counts")
        target = integer_total(math.fsum(values))
        floors = [math.floor(float(value)) for value in values]
        remainder = target - sum(floors)
        if not 0 <= remainder <= len(floors):
            raise ValueError("Invalid particle allocation remainder")
        order = np.argsort(-(values - np.asarray(floors)), kind="stable")
        for index in order[:remainder]:
            floors[index] += 1
        if sum(floors) != target:
            raise ValueError("Integer allocation failed to conserve hourly total")
        result[wet, hour] = floors
    return result


def particle_list(values, integers):
    if values.ndim == 2:
        return [particle_list(row, integers) for row in values]
    return [None if not np.isfinite(value) else int(value) if integers else float(value)
            for value in values]


def get_profile(
    source, sample, hours, max_depth, vertical_interpolate, time_interpolate,
    particles_as_integers=False, require_wacomm_depth=False,
):
    latitude, longitude, seafloor = (
        float(sample[name]) for name in ("LATITUDE", "LONGITUDE", "SEAFLOOR_DEPTH")
    )
    if not (
        -90 <= latitude <= 90
        and -180 <= longitude <= 180
        and np.isfinite(seafloor)
        and seafloor >= 0
    ):
        raise ValueError("Invalid sample coordinates or SEAFLOOR_DEPTH")
    sample_hour = sampling_hour(sample["DATE_TIME"])
    depths = np.arange(max_depth + 1)
    mask = np.zeros(depths.shape, dtype=bool)
    particles = np.full((len(depths), hours), np.nan)
    water_column_totals = np.full(hours, np.nan)
    model_water_depths = np.full(hours, np.nan)
    missing_hours = []
    cell = grid_shape = cell_position = None
    files_read = 0

    for column in range(hours):
        hour = sample_hour - timedelta(hours=column)
        location = archive_location(source, hour)
        try:
            with open_history(location) as history:
                lat, lon = history["lat_rho"], history["lon_rho"]
                if grid_shape != lat.shape or cell_position != (
                    float(lat[cell]),
                    float(lon[cell]),
                ):
                    cell = nearest_rho_cell(history, latitude, longitude)
                    grid_shape = lat.shape
                    cell_position = (float(lat[cell]), float(lon[cell]))
                if column == 0 and require_wacomm_depth:
                    matching_depth = float(numeric(history["h"][cell]))
                    if not np.isclose(seafloor, matching_depth, rtol=0, atol=1e-8):
                        raise ValueError(
                            f"CSV SEAFLOOR_DEPTH {seafloor} differs from matching WaCoMM h {matching_depth}; rebuild samples")
                (
                    particles[:, column],
                    model_water_depths[column],
                    water_column_totals[column],
                ) = hourly_profile(
                    history, hour, cell, depths, seafloor, vertical_interpolate
                )
                mask |= depths <= model_water_depths[column]
                files_read += 1
        except (OSError, KeyError, IndexError, RuntimeError, ValueError) as exc:
            missing_file = isinstance(exc, FileNotFoundError) or (
                isinstance(exc, HTTPError) and exc.code == 404
            )
            if not (time_interpolate and missing_file):
                raise ValueError(f"{hour.isoformat()} ({location}): {exc}") from exc
            missing_hours.append(column)

    if files_read == 0:
        raise ValueError(
            "No WACOMM history files found for the requested sampling window"
        )
    if missing_hours:
        interpolate_time(particles, water_column_totals, missing_hours)
    if particles_as_integers:
        particles = integer_particles(particles)
        for hour, total in enumerate(water_column_totals):
            if np.isfinite(total):
                water_column_totals[hour] = integer_total(total)
    depth_range_totals = np.nansum(particles, axis=0)
    depth_range_totals[~np.isfinite(particles).any(axis=0)] = np.nan
    return {
        "depth_reference": "WaCoMM h at sampling hour" if require_wacomm_depth else "Sample reference depth",
        "ID": sample["ID"],
        "DATE_TIME": sample["DATE_TIME"],
        "MPN": sample["MPN"],
        "MATRIX_ID": sample["MATRIX_ID"],
        "PARAMETER_ID": sample["PARAMETER_ID"],
        "AREA_ID": sample.get("AREA_ID"),
        "AREA_NAME": sample.get("AREA_NAME"),
        "SEAFLOOR_DEPTH": seafloor,
        "model_water_depth": np.where(
            np.isfinite(model_water_depths), model_water_depths, None
        ).tolist(),
        "particles": particle_list(particles, particles_as_integers),
        "mask": mask.astype(int).tolist(),
        "particle_totals": {
            "water_column": particle_list(water_column_totals, particles_as_integers),
            "depth_range": particle_list(depth_range_totals, particles_as_integers),
        },
    }


def plot_profile(profile, sample, filename):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import FuncNorm, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patheffects import Normal, Stroke
    from matplotlib.ticker import StrMethodFormatter

    values = np.asarray(profile["particles"], dtype=float)
    depth_count, hours = values.shape
    max_depth = depth_count - 1
    model_depth = np.asarray(profile["model_water_depth"], dtype=float)
    known_depth = model_depth[np.isfinite(model_depth)]
    model_label = (
        f"{known_depth.min():.2f}–{known_depth.max():.2f} m"
        if known_depth.size
        else "unavailable"
    )
    reference_depth = profile["SEAFLOOR_DEPTH"]
    depth_label = "WaCoMM bathymetry (h)" if profile.get("depth_reference", "").startswith("WaCoMM h") else "Sample reference depth"
    t0 = sampling_hour(profile["DATE_TIME"])
    first_hour = t0 - timedelta(hours=hours - 1)
    latitude, longitude = (float(sample[name]) for name in ("LATITUDE", "LONGITUDE"))
    lat_label = f"{abs(latitude):.4f}°{'N' if latitude >= 0 else 'S'}"
    lon_label = f"{abs(longitude):.4f}°{'E' if longitude >= 0 else 'W'}"

    figure = Figure(figsize=(16, 5.72))
    FigureCanvasAgg(figure)
    axis = figure.add_axes((67 / 1600, 75 / 572, 1303 / 1600, 439 / 572))
    color_axis = figure.add_axes((1470 / 1600, 75 / 572, 22 / 1600, 439 / 572))
    palette = ListedColormap(PARTICLE_COLORS, name="particles").with_extremes(
        bad="white"
    )
    positions = np.linspace(0, 1, len(COLOR_TICKS))
    transforms = (
        lambda counts: np.interp(counts, COLOR_TICKS, positions),
        lambda position: np.interp(position, positions, COLOR_TICKS),
    )
    scale = FuncNorm(
        transforms,
        vmin=COLOR_TICKS[0],
        vmax=COLOR_TICKS[-1],
        clip=True,
    )
    extent = (0.5 - hours, 0.5, max_depth + 0.5, -0.5)
    image = axis.imshow(
        values[:, ::-1],
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        cmap=palette,
        norm=scale,
    )
    below_seafloor = np.where(
        np.isfinite(model_depth),
        np.arange(depth_count)[:, None] > model_depth,
        np.asarray(profile["mask"])[:, None] == 0,
    )
    axis.imshow(
        np.ma.masked_where(~below_seafloor, np.ones(values.shape))[:, ::-1],
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(["#b0b0b0"]),
        zorder=0.1,
    )
    if reference_depth <= max_depth:
        axis.axhline(
            reference_depth,
            color="#4e4e4e",
            linestyle=":",
            linewidth=1.3,
            label=depth_label,
        )
    axis.set_yticks(np.arange(0, max_depth + 1, 10))
    axis.set_ylim(max_depth or 0.5, 0)
    ticks = list(range(1 - hours, 0, 6)) + [0]
    axis.set_xticks(range(1 - hours, 0, 3), minor=True)
    labels = []
    previous_date = None
    for offset in ticks:
        hour = t0 + timedelta(hours=offset)
        date_label = hour.strftime("%d/%m") if hour.date() != previous_date else ""
        labels.append(f"{date_label}\n{hour:%H:%M} ({offset:+d}h)")
        previous_date = hour.date()
    axis.set_xticks(ticks, labels, fontsize=8)
    axis.set_xlabel("Hours relative to t₀ (UTC)")
    axis.set_ylabel("Depth [m] ↓")
    area = " ".join(
        str(value) for value in (profile["AREA_ID"], profile["AREA_NAME"]) if value
    )
    identification = "   |   ".join(
        text
        for text in (profile["ID"], area, sample["MATRIX"], sample["PARAMETER"])
        if text
    )
    mpn = profile["MPN"] if profile["MPN"] is not None else "NA"
    axis.set_title(
        f"{identification}\n"
        f"Concentration (0–{max_depth} m)   lat={lat_label}   lon={lon_label}"
        f"   {depth_label}={reference_depth:.2f} m   WaCoMM water depth (h+ζ)={model_label}   "
        rf"$\mathbf{{MPN={mpn}}}$"
        "\n"
        f"t₀ = {t0:%Y%m%dZ%H%M}   |   range: {first_hour:%Y%m%dZ%H%M} → {t0:%Y%m%dZ%H%M}",
        fontsize=11,
        linespacing=1.05,
        pad=4,
    )
    axis.grid(color="#808080", linestyle="--", alpha=0.3)

    total_axis = axis.twinx()
    total_axis.set_yscale("function", functions=transforms)
    total_axis.set_ylim(COLOR_TICKS[0], COLOR_TICKS[-1])
    total_axis.set_yticks(COLOR_TICKS)
    total_axis.set_ylabel("Total particles [#]")
    offsets = np.arange(1 - hours, 1)
    for key, label, color, linestyle, width in (
        (
            "water_column",
            f"Surface to {depth_label} ({reference_depth:.2f} m)",
            "#005b3b",
            "-",
            3.2,
        ),
        ("depth_range", f"Surface to {max_depth} m", "#a02668", "--", 1.6),
    ):
        total_axis.plot(
            offsets,
            np.asarray(profile["particle_totals"][key], dtype=float)[::-1],
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=width,
            marker="o",
            markersize=1.8,
            path_effects=[Stroke(linewidth=4.2, foreground="white"), Normal()]
            if key == "water_column"
            else [],
        )
    total_axis.legend(
        handles=[*total_axis.get_lines(), *axis.get_lines()],
        loc="upper left",
        framealpha=0.95,
    )

    colorbar = figure.colorbar(
        image,
        cax=color_axis,
        ticks=COLOR_TICKS,
        format=StrMethodFormatter("{x:.0f}"),
    )
    colorbar.set_label("Number of particles [#]")
    figure.savefig(filename, format="png", dpi=100)


def main():
    parser = argparse.ArgumentParser(
        description="Write YYYYMMDDZHH00_ID.json using a sample and hourly WACOMM d03 history.",
        epilog="Columns run newest to oldest, including the sampling hour. Rows run from the "
        "surface through the maximum depth in one-meter steps. The mask marks depths "
        "that are wet in the model during the window. Each observed hour conserves the "
        "particle counts from sigma layers centered within the requested depth range. "
        "The JSON includes totals through the sample seafloor and the chosen maximum "
        "depth, plus hourly WACOMM water depth. SEAFLOOR_DEPTH is the workbook value.",
    )
    parser.add_argument(
        "source",
        help="history filename or YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00.nc template",
    )
    parser.add_argument("id", metavar="ID")
    parser.add_argument("matrix_id", metavar="MATRIX_ID")
    parser.add_argument("parameter_id", metavar="PARAMETER_ID")
    parser.add_argument(
        "--workbook", type=Path, default=DEFAULT_WORKBOOK, help="sample workbook path"
    )
    parser.add_argument(
        "--hours", type=int, default=72, help="number of hourly columns (default: 72)"
    )
    parser.add_argument(
        "--max-depth",
        "--max_depth",
        type=int,
        default=50,
        help="maximum depth in meters (default: 50)",
    )
    parser.add_argument(
        "--vertical-interpolate",
        action="store_true",
        help="use a limited linear density within sigma layers while conserving particle counts",
    )
    parser.add_argument(
        "--time-interpolate",
        action="store_true",
        help="linearly interpolate missing archive hours between available hours",
    )
    parser.add_argument(
        "--plot",
        nargs="?",
        const=True,
        type=Path,
        metavar="FILENAME.PNG",
        help="write a PNG heatmap (default filename: YYYYMMDDZHH00_ID.png, sampling hour UTC)",
    )
    parser.add_argument(
        "--particles_as_integers", "--particles-as-integers", action="store_true",
        help="allocate integer levels conserving hourly totals; reject fractional totals",
    )
    parser.add_argument(
        "--output",
        nargs="?",
        type=Path,
        metavar="FILENAME.JSON",
        help="write JSON to this filename (default: YYYYMMDDZHH00_ID.json, sampling hour UTC)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="directory for relative output filenames",
    )
    args = parser.parse_args()
    if args.hours < 1 or args.max_depth < 0:
        parser.error("--hours must be at least 1 and --max-depth must be nonnegative")
    if not args.id or any(separator in args.id for separator in ("/", "\\")):
        parser.error("ID must be usable as a filename")

    try:
        sample = find_sample(
            args.workbook,
            (args.id, args.matrix_id, args.parameter_id),
            include_labels=args.plot is not None,
        )
        stem = default_output_stem(sample)
        output = args.output_dir / (args.output or f"{stem}.json")
        plot = None
        if args.plot is not None:
            plot = args.output_dir / (f"{stem}.png" if args.plot is True else args.plot)
            if plot.resolve() == output.resolve():
                parser.error("--output and --plot must use different filenames")
        profile = get_profile(
            args.source,
            sample,
            args.hours,
            args.max_depth,
            args.vertical_interpolate,
            args.time_interpolate,
            args.particles_as_integers,
        )
        with TemporaryDirectory(dir=output.parent) as scratch:
            staged = Path(scratch) / output.name
            staged.write_text(
                json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            staged.replace(output)
        if plot is not None:
            with TemporaryDirectory(dir=plot.parent) as scratch:
                staged = Path(scratch) / plot.name
                plot_profile(profile, sample, staged)
                staged.replace(plot)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"{parser.prog}: {exc}")
    print(output)
    if plot is not None:
        print(plot)


if __name__ == "__main__":
    main()
