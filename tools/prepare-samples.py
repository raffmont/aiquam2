#!/usr/bin/env python3
"""Rebuild bivalve lab results against their matching WaCoMM history grids.

Python dependencies: openpyxl, numpy, scipy, netCDF4, pyproj, shapely, matplotlib.
Legacy .xls inputs use xlrd or LibreOffice (soffice). Workbook export uses
Node.js and @oai/artifact-tool. Run with --help for paths and overrides.
"""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation
import json
import hashlib
from math import isfinite
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import url2pathname
from zoneinfo import ZoneInfo

from netCDF4 import Dataset, num2date
import numpy as np
from pyproj import Geod, Transformer
from scipy.spatial import cKDTree
from shapely import intersects_xy
from shapely.geometry import Point, shape
from shapely.ops import transform


HEADERS = "ID DATE_TIME LATITUDE LONGITUDE SEAFLOOR_DEPTH MATRIX_ID PARAMETER_ID AREA_ID NPM NOTE ACTIVE".split()
GEOD = Geod(ellps="WGS84")
PROJECT = Transformer.from_crs(4326, 32633, always_xy=True).transform
RUNTIME = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"


def excel_reader():
    try:
        from openpyxl import load_workbook
    except ModuleNotFoundError as exc:
        if exc.name != "openpyxl":
            raise
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        bundled_packages = RUNTIME / "python" / "lib" / version / "site-packages"
        if not (bundled_packages / "openpyxl").is_dir():
            raise
        sys.path.append(str(bundled_packages))
        from openpyxl import load_workbook
    return load_workbook


@dataclass(frozen=True)
class Record:
    file: str
    sheet: str
    row: int
    campione: str
    sheet_number: str
    date_time: datetime
    position: tuple[float, float]
    matrix: str
    parameter: str
    result: object
    unit: object


@dataclass(frozen=True)
class Location:
    source: tuple[float, float]
    final: tuple[float, float]
    cell: tuple[int, int]
    depth: float | None
    source_areas: tuple[str, ...]
    boundary_area: str | None
    area: str | None
    outside_distance: float
    shift: float
    note: str | None
    activity_issue: str | None

    @property
    def inconsistent(self):
        return not self.source_areas and self.boundary_area is None

    @property
    def active(self):
        return self.activity_issue is None


def lab_workbook(path):
    """Read original XLS without converting or altering its cells."""
    if path.suffix.lower() != ".xls":
        return excel_reader()(path, read_only=True, data_only=True)
    import xlrd
    book = xlrd.open_workbook(path)
    sheets = []
    for sheet in book.sheets():
        rows = []
        for index in range(sheet.nrows):
            rows.append(tuple(
                xlrd.xldate_as_datetime(cell.value, book.datemode)
                if cell.ctype == xlrd.XL_CELL_DATE else
                None if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK) else
                int(cell.value) if cell.ctype == xlrd.XL_CELL_NUMBER and cell.value.is_integer() else cell.value
                for cell in sheet.row(index)))
        sheets.append(SimpleNamespace(title=sheet.name, values=rows))
    class LabWorkbook(list):
        def close(self):
            book.release_resources()
    return LabWorkbook(sheets)


def load_records(sources, scratch, soffice):
    required = {"NUMERO SCHEDA", "DATA PRELIEVO", "LATITUDINE", "LONGITUDINE", "MATRICE", "PARAMETRO/ANALITA", "ESITO"}
    for index, source in enumerate(sources):
        if source.suffix.lower() == ".xls" and shutil.which(soffice):
            converted = scratch / f"xls-{index}"
            converted.mkdir()
            subprocess.run([
                soffice, f"-env:UserInstallation={(scratch / 'lo').as_uri()}", "--headless",
                "--convert-to", "xlsx", "--outdir", str(converted), str(source),
            ], check=True, capture_output=True, text=True)
            path = converted / f"{source.stem}.xlsx"
            if not path.exists():
                raise ValueError(f"LibreOffice did not convert {source}")
        else:
            path = source
        workbook = lab_workbook(path)
        try:
            found = False
            for sheet in workbook:
                rows = iter(sheet.values)
                columns = next(rows, ())
                if not required.issubset(columns):
                    continue
                found = True
                for line, values in enumerate(rows, 2):
                    if all(value is None for value in values):
                        continue
                    row = dict(zip(columns, values))
                    try:
                        local_date = row["DATA PRELIEVO"]
                        if isinstance(local_date, date) and not isinstance(local_date, datetime):
                            local_date = datetime.combine(local_date, time())
                        if not isinstance(local_date, datetime):
                            raise ValueError("invalid DATA PRELIEVO")
                        lat, lon = (float(str(row[name]).replace(",", ".")) for name in ("LATITUDINE", "LONGITUDINE"))
                        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                            raise ValueError("invalid coordinate")
                        sheet_number, matrix, parameter = (str(row[name] or "").strip() for name in (
                            "NUMERO SCHEDA", "MATRICE", "PARAMETRO/ANALITA",
                        ))
                        if not sheet_number or not matrix or not parameter:
                            raise ValueError("missing sheet number, matrix, or parameter")
                    except ValueError as exc:
                        raise ValueError(f"{source.name}/{sheet.title} row {line}: {exc}") from exc
                    yield Record(source.name, sheet.title, line, str(row.get("CAMPIONE") or "").strip(),
                                 sheet_number, local_date, (lat, lon), matrix, parameter, row["ESITO"], row.get("UNITA MISURA"))
            if not found:
                raise ValueError(f"No lab header found in {source}")
        finally:
            workbook.close()


def sample_ids(records):
    by_id = defaultdict(dict)
    proxy_counts = Counter(r.sheet_number for r in records if not r.campione)
    keys = []
    for record in records:
        base = record.campione or record.sheet_number
        key = (record.date_time.year, record.file, record.sheet, record.sheet_number,
               record.date_time, record.position, record.matrix)
        by_id[base].setdefault(key, record.row)
        keys.append((base, key))

    for record, (base, key) in zip(records, keys, strict=True):
        matches = by_id[base]
        if not record.campione and proxy_counts[base] > 1:
            yield f"{base}@{key[0]}:{record.file}:{record.sheet}:R{record.row}"
        elif len(matches) == 1:
            yield base
        elif sum(item[0] == key[0] for item in matches) == 1:
            yield f"{base}@{key[0]}"
        else:
            yield f"{base}@{key[0]}:{record.file}:{record.sheet}:R{matches[key]}"


def normalized_result(raw):
    if raw is None or not str(raw).strip():
        return None, "Missing"
    value = str(raw).strip()
    if value.upper() == "NEGATIVO":
        return 18, "NEGATIVO mapped to 18"
    try:
        number = float(Decimal(value.replace(",", ".")))
    except (InvalidOperation, OverflowError):
        return None, "Nonnumeric"
    return (number, "Numeric") if isfinite(number) else (None, "Nonnumeric")


def iso_utc(value, zone):
    if value.time() == time():
        value = value.replace(hour=12)
    return value.replace(tzinfo=zone).astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def area_polygons(path):
    collection = json.loads(path.read_text(encoding="utf-8"))
    areas = {}
    for feature in collection["features"]:
        code = str(feature["properties"]["CODICE"])
        polygon = shape(feature["geometry"])
        if code in areas or polygon.is_empty or not polygon.is_valid or polygon.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Invalid or duplicate polygon for CODICE {code}")
        areas[code] = polygon
    if not areas:
        raise ValueError("The GeoJSON does not contain any polygons")
    return dict(sorted(areas.items()))


def unit_vectors(latitudes, longitudes):
    lat = np.deg2rad(latitudes)
    lon = np.deg2rad(longitudes)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def history_location(template, hour):
    import re
    parsed = urlsplit(template)
    match = re.search(r"YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00\.nc$|\d{4}/\d{2}/\d{2}/wcm3_d03_\d{8}Z\d{2}00\.nc$", parsed.path)
    if not match:
        raise ValueError("WaCoMM source must end in the documented history path or template")
    path = parsed.path[:match.start()] + hour.strftime("%Y/%m/%d/wcm3_d03_%Y%m%dZ%H00.nc")
    if parsed.scheme in ("http", "https"):
        return parsed._replace(path=path, fragment="").geturl()
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
        return Path(url2pathname(path))
    if not parsed.scheme:
        return Path(path)
    raise ValueError("Expected HTTP(S) URL, file URI, or local path")


class WaCommGrid:
    previous = None

    def __init__(self, location, hour, minimum_depth, areas):
        with Dataset(f"{location}#mode=bytes" if isinstance(location, str) else location) as source:
            time_axis = source["ocean_time"]
            timestamp = num2date(time_axis[0], time_axis.units, calendar=getattr(time_axis, "calendar", "standard"))
            if (timestamp.year, timestamp.month, timestamp.day, timestamp.hour) != (
                    hour.year, hour.month, hour.day, hour.hour):
                raise ValueError(f"WaCoMM ocean_time differs from {hour.isoformat()}: {location}")
            names = ("lat_rho", "lon_rho", "mask_rho", "h")
            if len({source[name].dimensions for name in names}) != 1 or len(source["h"].dimensions) != 2:
                raise ValueError("Expected matching two-dimensional WaCoMM RHO variables")
            self.lat, self.lon, self.mask, self.depth = (
                np.ma.asarray(source[name][:], dtype=float).filled(np.nan) for name in names
            )
            surface = np.ma.asarray(source["zeta"][0], dtype=float)
            zeta = surface.filled(np.nan)
            valid_water = (~np.ma.getmaskarray(surface) & np.isfinite(zeta)
                           & (np.abs(zeta) < 1e30) & (self.depth + zeta > 0))
            if not np.any(self.mask == 1):
                self.mask = np.where(valid_water, 1.0, 0.0)
            else:
                self.mask = np.where((self.mask == 1) & valid_water, 1.0, 0.0)
        if not np.isfinite(self.lat).all() or not np.isfinite(self.lon).all():
            raise ValueError("WaCoMM history file contains invalid cell coordinates")
        self.eligible = (self.mask == 1) & np.isfinite(self.depth) & (self.depth >= minimum_depth)
        self.water = np.flatnonzero(self.eligible.ravel())
        if not len(self.water):
            raise ValueError(f"No WaCoMM water cell meets the {minimum_depth:g} m minimum")
        previous = WaCommGrid.previous
        self.area_signature = tuple((code, area.wkb) for code, area in areas.items())
        same_coordinates = previous is not None and np.array_equal(self.lat, previous.lat) and np.array_equal(self.lon, previous.lon)
        if same_coordinates and np.array_equal(self.eligible, previous.eligible) and self.area_signature == previous.area_signature:
            self.all_cells = previous.all_cells
            self.water_cells = previous.water_cells
            self.area_cells = previous.area_cells
            WaCommGrid.previous = self
            return
        vectors = unit_vectors(self.lat.ravel(), self.lon.ravel())
        self.all_cells = previous.all_cells if same_coordinates else cKDTree(vectors)
        self.water_cells = cKDTree(vectors[self.water])
        self.area_cells = {}
        for code, area in areas.items():
            west, south, east, north = area.bounds
            inside_bbox = (self.lon >= west) & (self.lon <= east) & (self.lat >= south) & (self.lat <= north)
            candidates = np.flatnonzero((inside_bbox & self.eligible).ravel())
            self.area_cells[code] = candidates[
                intersects_xy(area, self.lon.ravel()[candidates], self.lat.ravel()[candidates])
            ]
        WaCommGrid.previous = self

    def distances(self, lat, lon, indices):
        return GEOD.inv(np.full(len(indices), lon), np.full(len(indices), lat),
                        self.lon.ravel()[indices], self.lat.ravel()[indices])[2]

    def nearest(self, position, water_only=False, candidates=None):
        lat, lon = position
        if candidates is None:
            tree = self.water_cells if water_only else self.all_cells
            vector = unit_vectors([lat], [lon])[0]
            approximate = tree.query(vector)[1]
            first = self.water[approximate] if water_only else approximate
            limit = self.distances(lat, lon, np.array([first]))[0]
            # The minimum WGS84 curvature radius bounds the possible closer cells.
            chord = 2 * np.sin(limit / (2 * 6_335_000))
            candidates = np.array(tree.query_ball_point(vector, chord + 1e-12), dtype=int)
            if water_only:
                candidates = self.water[candidates]
        candidates = np.sort(candidates)
        best = candidates[self.distances(lat, lon, candidates).argmin()]
        return tuple(map(int, np.unravel_index(best, self.lat.shape)))


def polygon_distances(lat, lon, projected):
    point = Point(PROJECT(lon, lat))
    return {code: polygon.distance(point) for code, polygon in projected.items()}


def locate(positions, grid, areas, minimum_depth, boundary_tolerance, max_distance):
    projected = {code: transform(PROJECT, polygon) for code, polygon in areas.items()}
    matches = {}
    for source in sorted(set(positions)):
        lat, lon = source
        point = Point(lon, lat)
        source_areas = tuple(code for code, polygon in areas.items() if polygon.covers(point))
        source_cell = grid.nearest(source)
        cell, final = source_cell, source
        notes = []
        distance = 0.0
        boundary_area = None
        if not source_areas:
            distances = polygon_distances(lat, lon, projected)
            distance = min(distances.values())
            nearby = [code for code, meters in distances.items() if meters <= boundary_tolerance]
            if len(nearby) == 1:
                boundary_area = nearby[0]
                notes.append(f"Source point is {distance:.2f} m outside area {boundary_area}. Matched with the {boundary_tolerance:g} m boundary tolerance.")
            else:
                separation = f"{distance:.2f} m" if distance < 1000 else f"{distance / 1000:.2f} km"
                notes.append(f"Possible source coordinate error. Outside all banchi areas ({separation} to nearest).")
                if nearby:
                    notes.append("More than one area is within the boundary tolerance.")

        intended_areas = (boundary_area,) if boundary_area else source_areas
        preferred = [grid.area_cells[code] for code in intended_areas if len(grid.area_cells[code])]
        if not grid.eligible[cell] or (boundary_area and preferred):
            if intended_areas and not preferred:
                notes.append(f"Area {', '.join(intended_areas)} has no WaCoMM water-cell center at least {minimum_depth:g} m deep.")
            cell = grid.nearest(source, water_only=True, candidates=np.unique(np.concatenate(preferred)) if preferred else None)
            final = float(grid.lat[cell]), float(grid.lon[cell])
            shift = GEOD.inv(lon, lat, final[1], final[0])[2]
            if boundary_area and preferred:
                notes.append(f"Moved {shift:,.0f} m to qualifying water in area {boundary_area}.")
            else:
                reason = "land" if grid.mask[source_cell] == 0 else f"less than {minimum_depth:g} m deep or unavailable"
                notes.append(f"Moved {shift:,.0f} m to qualifying water. Original WaCoMM cell was {reason}.")
        else:
            shift = 0.0
            if boundary_area:
                notes.append(f"Area {boundary_area} has no WaCoMM water-cell center at least {minimum_depth:g} m deep.")
        final_areas = [code for code, polygon in areas.items() if polygon.covers(Point(final[1], final[0]))]
        area = next((code for code in intended_areas if code in final_areas), min(final_areas, default=None))
        if intended_areas and area not in intended_areas:
            notes.append("Final coordinate falls outside the source or nearby area.")
        if distance > max_distance:
            activity_issue = "Beyond maximum distance"
            notes.append(f"Inactive. Original position is more than {max_distance:g} m from the nearest area.")
        elif not intended_areas:
            activity_issue = "Unresolved source area"
            notes.append("Inactive. The source location has no reliable area match.")
        elif area not in intended_areas or not grid.eligible[cell]:
            activity_issue = "Final position failed area or depth check"
            notes.append("Inactive. The final position fails the intended area or WaCoMM water and depth check.")
        else:
            activity_issue = None
        matches[source] = Location(source, final, cell, float(grid.depth[cell]), source_areas, boundary_area,
                                    area, distance, shift, " ".join(notes) or None, activity_issue)
    return matches


def omitted_locations(locations, areas, avoid):
    excluded_areas = {code: polygon for code, polygon in areas.items() if code in avoid}
    return {
        position for position, loc in locations.items()
        if avoid.intersection(loc.source_areas) or loc.boundary_area in avoid
        or any(polygon.covers(Point(loc.final[1], loc.final[0])) for polygon in excluded_areas.values())
    }


def missing_locations(positions, areas, location):
    """Retain unverified samples as inactive, with no invented model depth."""
    projected = {code: transform(PROJECT, polygon) for code, polygon in areas.items()}
    matches = {}
    for position in positions:
        lat, lon = position
        codes = tuple(code for code, polygon in areas.items() if polygon.covers(Point(lon, lat)))
        distance = 0.0 if codes else min(polygon_distances(lat, lon, projected).values())
        matches[position] = Location(
            position, position, (-1, -1), None, codes, None, min(codes, default=None),
            distance, 0.0, f"Inactive. Matching WaCoMM history unavailable: {location}. "
            "Coordinates were not adjusted and SEAFLOOR_DEPTH is unavailable.", "Missing WaCoMM history")
    return matches


def make_tables(records, locations, excluded, source_names, grid_name, area_name, zone,
                minimum_depth, max_boundary_tolerance, max_distance, avoid):
    samples = [HEADERS]
    source_rows = [[
        "SAMPLES_ROW", "ID", "SOURCE_FILE", "SOURCE_SHEET", "SOURCE_ROW", "CAMPIONE", "NUMERO SCHEDA",
        "ORIGINAL_LATITUDE", "ORIGINAL_LONGITUDE", "SOURCE_AREA_IDS", "ESITO", "UNITA MISURA",
        "WACOMM_ETA", "WACOMM_XI", "ADJUSTMENT_M", "DISTANCE_TO_AREA_M", "RESULT_STATUS", "NEAR_BOUNDARY_AREA_ID",
    ]]
    normalized = [(r, identifier, *normalized_result(r.result)) for r, identifier in zip(records, sample_ids(records), strict=True)]
    valid_results = [r for r, _, value, _ in normalized if value is not None]
    matrix = {label: f"M{i:03d}" for i, label in enumerate(sorted({r.matrix for r in valid_results}, key=str.casefold), 1)}
    parameters = {label: f"P{i:03d}" for i, label in enumerate(sorted({r.parameter for r in valid_results}, key=str.casefold), 1)}
    units = defaultdict(set)
    counts = defaultdict(Counter)
    used = Counter()
    identities = defaultdict(set)
    for record, identifier, value, result_status in normalized:
        count = counts[record.file]
        count["read"] += 1
        timestamp = iso_utc(record.date_time, zone)
        key = (record.position, timestamp)
        if key in excluded:
            count["avoided"] += 1
            continue
        count[result_status] += 1
        if value is None:
            continue
        count["kept"] += 1
        location = locations[key]
        used[key] += 1
        if record.unit:
            units[record.parameter].add(str(record.unit))
        identities[identifier].add((record.file, record.sheet_number, timestamp, record.position, record.matrix))
        samples.append([identifier, timestamp, *location.final, location.depth, matrix[record.matrix],
                        parameters[record.parameter], location.area, value, location.note, location.active])
        source_rows.append([len(samples), identifier, record.file, record.sheet, record.row, record.campione or None,
                            record.sheet_number, *record.position, ", ".join(location.source_areas) or None,
                            str(record.result), record.unit, *location.cell, location.shift, location.outside_distance,
                            result_status, location.boundary_area])
    if len(samples) == 1 or any(len(values) != 1 for values in identities.values()):
        raise ValueError("No retained results or conflicting sample identities")
    selected = {p: locations[p] for p in used}
    inactive = Counter()
    for position, count in used.items():
        issue = selected[position].activity_issue
        if issue:
            inactive[issue] += count
    statistics = {
        "Source rows in avoided areas": sum(c["avoided"] for c in counts.values()),
        "Source locations in avoided areas": len(excluded),
        "Retained result rows": len(samples) - 1,
        "Distinct output sample IDs": len(identities),
        "Distinct source locations": len({loc.source for loc in selected.values()}),
        "Active result rows": sum(row[-1] for row in samples[1:]),
        "Inactive result rows": sum(inactive.values()),
        "Active source locations": sum(loc.active for loc in selected.values()),
        "Inactive source locations": sum(not loc.active for loc in selected.values()),
        "Inactive rows beyond maximum distance": inactive["Beyond maximum distance"],
        "Inactive rows with unresolved source area": inactive["Unresolved source area"],
        "Inactive rows failing final area or depth check": inactive["Final position failed area or depth check"],
        "Inactive rows missing WaCoMM history": inactive["Missing WaCoMM history"],
        "Adjusted result rows": sum(n for p, n in used.items() if selected[p].shift),
        "Adjusted source locations": sum(bool(loc.shift) for loc in selected.values()),
        "Result rows with source coordinates outside areas": sum(n for p, n in used.items() if not selected[p].source_areas),
        "Source locations outside areas": sum(not loc.source_areas for loc in selected.values()),
        "Source locations matched to a nearby boundary": sum(loc.boundary_area is not None for loc in selected.values()),
        "Source locations assigned to their nearby area": sum(loc.boundary_area is not None and loc.area == loc.boundary_area for loc in selected.values()),
        "Source locations with possible coordinate errors": sum(loc.inconsistent for loc in selected.values()),
        "Result rows with blank AREA_ID": sum(row[7] is None for row in samples[1:]),
        "Minimum assigned depth (m)": min((loc.depth for loc in selected.values() if loc.depth is not None), default=None),
        "Maximum move (m)": max(loc.shift for loc in selected.values()),
        "Maximum active move (m)": max((loc.shift for loc in selected.values() if loc.active), default=None),
    }
    checks = [["SOURCE_FILE", "READ", "RETAINED", "AVOIDED AREA", "MISSING ESITO", "NONNUMERIC ESITO", "NEGATIVO TO 18"]]
    for name in source_names:
        c = counts[name]
        if c["read"] != c["kept"] + c["avoided"] + c["Missing"] + c["Nonnumeric"]:
            raise ValueError(f"Result counts do not reconcile for {name}")
        checks.append([name, c["read"], c["kept"], c["avoided"], c["Missing"], c["Nonnumeric"], c["NEGATIVO mapped to 18"]])
    return {
        "samples": samples, "sources": source_rows, "checks": checks,
        "metrics": [["CONSISTENCY CHECK", "VALUE"], *map(list, statistics.items())],
        "matrix": [["MATRIX_ID", "SOURCE MATRIX"], *[[code, label] for label, code in matrix.items()]],
        "parameters": [["PARAMETER_ID", "SOURCE PARAMETER", "SOURCE UNITS"], *[
            [code, label, " | ".join(sorted(units[label])) or None] for label, code in parameters.items()
        ]],
        "notes": [
            ["SETTING", "METHOD"],
            ["Sampling time", f"Missing times use noon in {zone.key}. DATE_TIME is ISO 8601 UTC."],
            ["Sample IDs", "Uses CAMPIONE. Where absent, uses NUMERO SCHEDA and gives repeated numbers provisional row IDs. Reused or conflicting identifiers receive suffixes."],
            ["NPM", "Numeric ESITO is retained. NEGATIVO is mapped to 18. Missing or other nonnumeric results are excluded. Source units vary by parameter."],
            ["Grid", f"{grid_name}. Each result uses its matching WaCoMM history hour and RHO grid. Water is mask_rho = 1, or valid zeta where a legacy mask is unwritten. SEAFLOOR_DEPTH is h in meters."],
            ["Missing history", "If the matching WaCoMM file is absent, retain the row as inactive with blank depth and an explanatory note. Never substitute a different date or grid. Grid indices -1 mean unavailable."],
            ["Minimum depth", f"{minimum_depth:g} m. Moves prefer a qualifying cell in the original or uniquely nearby polygon when available."],
            ["Areas", f"{area_name}. AREA_ID copies CODICE at the final position. It is blank outside all polygons. A source polygon is preferred in an overlap."],
            ["Boundary tolerance", f"An outside point within {max_boundary_tolerance:g} m of exactly one polygon is treated as near its boundary. AREA_ID still requires exact polygon coverage at the final location."],
            ["Avoided areas", f"{', '.join(sorted(avoid)) or 'None'}. Rows are excluded when the source area, unique near-boundary match, or final point belongs to an avoided polygon."],
            ["Coordinate warning", "NOTE flags points outside all polygons without a unique near-boundary match. Outside points can represent an unlisted site or incorrect coordinates."],
            ["Active result", "ACTIVE is true when the source area resolves and the final point lies in that area in a qualifying WaCoMM water cell. All other rows are inactive."],
            ["Maximum distance", f"ACTIVE is false when the original point is more than {max_distance:g} m from its nearest polygon. The distance is measured before relocation."],
            ["Source rows", "Original coordinates and results link to Samples by SAMPLES_ROW. WaCoMM grid indices are zero-based. Distances are in meters."],
            ["Code scope", "Codes map to source labels after trimming outer whitespace. Distinct source labels remain separately coded."],
        ],
    }, selected, statistics


WORKBOOK_JS = """
import fs from "node:fs/promises";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";
const [dataPath, output, preview] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(dataPath, "utf8"));
const book = Workbook.create();
const font = { name: "Arial", size: 10, color: "#18232F" };
function sheet(name) {
  const s = book.worksheets.add(name);
  s.showGridLines = false;
  s.freezePanes.freezeRows(1);
  return s;
}
function grid(s, rows, widths, startRow = 0, startCol = 0) {
  for (let i = 0; i < rows.length; i += 1000) {
    const block = rows.slice(i, i + 1000);
    s.getRangeByIndexes(startRow + i, startCol, block.length, widths.length).values = block;
  }
  s.getRangeByIndexes(startRow, startCol, rows.length, widths.length).format.font = font;
  widths.forEach((w, i) => {
    s.getCell(startRow, startCol + i).format.columnWidthPx = w;
  });
  s.getRangeByIndexes(startRow, startCol, 1, widths.length).format = {
    fill: "#234562", font: { ...font, color: "#FFFFFF", bold: true },
    rowHeight: 22, verticalAlignment: "center",
  };
}
function table(s, range, name) {
  const t = s.tables.add(range, true, name);
  t.style = "TableStyleMedium2";
  t.showFilterButton = true;
}
const s = sheet("Samples");
const length = data.samples.length;
s.getRange(`B2:B${length}`).setNumberFormat("@");
s.getRange(`H2:H${length}`).setNumberFormat("@");
grid(s, data.samples, [310, 190, 105, 112, 150, 110, 120, 100, 85, 600, 92]);
s.getRange(`C2:D${length}`).setNumberFormat("0.00000000");
s.getRange(`E2:E${length}`).setNumberFormat("0.00");
s.getRange(`J2:J${length}`).format.wrapText = true;
for (let i = 1; i < length;) {
  const note = data.samples[i][9];
  let end = i + 1;
  while (end < length && data.samples[end][9] === note) end += 1;
  if (note) s.getRange(`J${i + 1}:J${end}`).format.rowHeight = note.length > 250 ? 63 : note.length > 180 ? 46 : 32;
  i = end;
}
table(s, `A1:K${length}`, "LabSamples");
const c = sheet("Codebook");
grid(c, data.matrix, [130, 535]);
c.getRange("C1").format.columnWidthPx = 22;
grid(c, data.parameters, [125, 550, 380], 0, 3);
const start = data.matrix.length + 2;
grid(c, data.notes, [130, 535], start);
const notes = c.getRangeByIndexes(start + 1, 0, data.notes.length - 1, 2);
notes.format.wrapText = true;
notes.format.rowHeight = 39;
notes.format.verticalAlignment = "center";
const a = sheet("Source rows");
a.getRange(`K2:K${data.sources.length}`).setNumberFormat("@");
a.getRange(`R2:R${data.sources.length}`).setNumberFormat("@");
grid(a, data.sources, [142, 310, 135, 135, 126, 150, 160, 163, 172, 160, 225, 245, 109, 105, 145, 170, 185, 235]);
a.getRange(`O2:P${data.sources.length}`).setNumberFormat("0.00");
table(a, `A1:R${data.sources.length}`, "LabSourceRows");
const q = sheet("Checks");
grid(q, data.checks, [189, 95, 116, 128, 140, 160, 150]);
grid(q, data.metrics, [445, 135], data.checks.length + 2);
q.getRange("A1").format.columnWidthPx = 445;
book.recalculate();
if (preview) {
  for (const [name, range] of [["Samples", "A1:K9"], ["Codebook", `A${start + 1}:C${start + data.notes.length}`],
                               ["Source rows", "H1:R10"], ["Checks", "A1:G33"]]) {
    const png = await book.render({ sheetName: name, range, scale: 1, format: "png" });
    await fs.writeFile(preview + "/" + name + ".png", new Uint8Array(await png.arrayBuffer()));
  }
}
await (await SpreadsheetFile.exportXlsx(book)).save(output);
"""


def export_workbook(tables, scratch, args):
    if args.artifact_modules:
        modules = args.artifact_modules.resolve()
    else:
        candidates = [Path.cwd() / "node_modules", RUNTIME / "node/node_modules"]
        modules = next((p for p in candidates if (p / "@oai/artifact-tool").is_dir()), candidates[0])
    if not (modules / "@oai/artifact-tool").exists():
        raise ValueError("Set --artifact-modules to a node_modules directory containing @oai/artifact-tool")
    (scratch / "node_modules").symlink_to(modules, target_is_directory=True)
    payload, builder, workbook = (scratch / name for name in ("tables.json", "write.mjs", "samples.xlsx"))
    payload.write_text(json.dumps(tables, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    builder.write_text(WORKBOOK_JS, encoding="utf-8")
    command = [args.node, str(builder), str(payload), str(workbook)]
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        command.append(str(args.preview_dir.resolve()))
    subprocess.run(command, check=True)
    return workbook


def verify_workbook(path, tables, locations, areas, minimum_depth, max_boundary_tolerance, max_distance, avoid,
                    eligible_areas):
    """eligible_areas maps each UTC sampling hour to the areas with qualifying WaCoMM cells."""
    book = excel_reader()(path, read_only=True, data_only=True)
    projected = {code: transform(PROJECT, polygon) for code, polygon in areas.items()}
    try:
        for key, title in (("samples", "Samples"), ("sources", "Source rows"), ("checks", "Checks")):
            rows = iter(book[title].values)
            for expected in tables[key]:
                actual = next(rows)
                for left, right in zip(expected, actual[:len(expected)], strict=True):
                    if isinstance(left, float):
                        if not isinstance(right, (float, int)) or not np.isclose(left, right, rtol=1e-14, atol=1e-12):
                            raise ValueError(f"Numeric mismatch in {title}: {left!r} versus {right!r}")
                    elif left != right:
                        raise ValueError(f"Value mismatch in {title}: {left!r} versus {right!r}")
            if key != "checks" and next(rows, None) is not None:
                raise ValueError(f"Unexpected extra row in {title}")
        samples = iter(book["Samples"].values)
        sources = iter(book["Source rows"].values)
        next(samples)
        next(sources)
        checked = set()
        for index, (sample, source) in enumerate(zip(samples, sources, strict=True), 2):
            if source[:2] != (index, sample[0]):
                raise ValueError(f"Broken sample-to-source link at row {index}")
            _, timestamp, lat, lon, depth, _, _, code, npm, note, active = sample
            if not (timestamp.endswith("Z") and datetime.fromisoformat(timestamp).utcoffset().total_seconds() == 0
                    and isinstance(npm, (float, int)) and depth >= minimum_depth and type(active) is bool):
                raise ValueError(f"Invalid result at row {index}")
            original = source[7:9]
            position_key = (timestamp, lat, lon, depth, code, *original)
            if position_key in checked:
                continue
            match = locations[(tuple(original), timestamp)]
            cell = match.cell
            if cell != source[12:14] or (lat, lon) != match.final or not np.isclose(depth, match.depth):
                raise ValueError(f"Grid mismatch at row {index}")
            final_codes = {label for label, polygon in areas.items() if polygon.covers(Point(lon, lat))}
            if final_codes and code not in final_codes or not final_codes and code is not None:
                raise ValueError(f"Polygon mismatch at row {index}")
            original_codes = {label for label, polygon in areas.items() if polygon.covers(Point(original[1], original[0]))}
            nearby = []
            nearest_distance = 0.0
            if not original_codes:
                distances = polygon_distances(*original, projected)
                nearest_distance = min(distances.values())
                nearby = [area for area, distance in distances.items() if distance <= max_boundary_tolerance]
            expected_boundary_area = nearby[0] if len(nearby) == 1 else None
            if avoid.intersection(original_codes | final_codes) or expected_boundary_area in avoid:
                raise ValueError(f"Avoided area present at row {index}")
            if source[17] != expected_boundary_area:
                raise ValueError(f"Boundary area mismatch at row {index}")
            if (expected_boundary_area and expected_boundary_area in eligible_areas.get(timestamp, ())
                    and code != expected_boundary_area):
                raise ValueError(f"Near-boundary position was not assigned to its eligible area at row {index}")
            if (not original_codes and expected_boundary_area is None) != bool(note and "Possible source coordinate error" in note):
                raise ValueError(f"Source-coordinate warning mismatch at row {index}")
            possible_areas = {expected_boundary_area} if expected_boundary_area else original_codes
            if active != (code in possible_areas and nearest_distance <= max_distance and depth >= minimum_depth):
                raise ValueError(f"ACTIVE consistency mismatch at row {index}")
            checked.add(position_key)
    finally:
        book.close()
    print(f"Verified {len(tables['samples']) - 1:,} exported rows and {len(checked)} source-to-final locations against WaCoMM and area polygons.")


def plot_locations(path, locations, areas, grid, minimum_depth, avoid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from shapely.plotting import plot_polygon

    stride = max(1, max(grid.lat.shape) // 525)
    roi = (slice(None, None, stride), slice(None, None, stride))
    x, y = grid.lon[roi], grid.lat[roi]
    coast = np.where(grid.mask[roi] == 1, 1.0, 0.0)
    points = [(location, location.source[::-1], location.final[::-1]) for location in locations.values()]
    reference_latitude = np.mean([location.source[0] for location in locations.values()])
    figure, axes = plt.subplots(1, 2, figsize=(13.7, 7.4), gridspec_kw={"width_ratios": [1, 1.3]})
    figure.subplots_adjust(left=.085, right=.975, bottom=.20, top=.855, wspace=.24)
    figure.suptitle("Bivalve sampling locations and banchi areas", x=.085, y=.974,
                    ha="left", fontsize=21, fontweight="bold", color="#172d3c")
    active = sum(location.active for location in locations.values())
    figure.text(.085, .915, f"{active} active and {len(locations) - active} inactive source locations · "
                            f"Final WaCoMM water cells at least {minimum_depth:g} m deep"
                            + (f" · Excludes {', '.join(sorted(avoid))}" if avoid else ""),
                fontsize=11, color="#435b68")
    land, sea = "#e9e7df", "#f0f7fa"
    area_fill, area_line = "#a8d6c5", "#237d69"
    unchanged, adjusted, outside, inactive = "#235c87", "#c46a14", "#aa2757", "#495768"
    for axis, title in zip(axes, ("All source locations", "Banchi area detail"), strict=True):
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#172d3c", pad=10)
        axis.set_facecolor(sea)
        axis.contourf(x, y, coast, levels=[-.1, .5, 1.1], colors=[land, sea], antialiased=True, zorder=0)
        axis.contour(x, y, coast, levels=[.5], colors=["#91a2a8"], linewidths=.65, zorder=1)
        for code, polygon in areas.items():
            for part in getattr(polygon, "geoms", [polygon]):
                fill, edge = ("#dddbe4", "#685e7a") if code in avoid else (area_fill, area_line)
                plot_polygon(part, ax=axis, add_points=False, facecolor=fill, edgecolor=edge, linewidth=.95, zorder=2)
        for match, original, final in points:
            if match.shift:
                axis.plot([original[0], final[0]], [original[1], final[1]], color=outside if match.inconsistent else adjusted,
                          alpha=.55, linewidth=.8, zorder=3)
            if match.inconsistent:
                axis.scatter(*original, marker="x", s=30, color=outside, linewidths=1.3, zorder=7)
            if not match.active:
                axis.scatter(*final, marker="s", s=56, facecolor="none", edgecolor=inactive, linewidths=1.25, zorder=5)
            if match.shift:
                axis.scatter(*final, marker="o", s=27, facecolor="white", edgecolor=adjusted, linewidths=1.25, zorder=6)
            elif match.active:
                axis.scatter(*final, marker=".", s=26, color=unchanged, zorder=5)
        axis.set_aspect(1 / np.cos(np.deg2rad(reference_latitude)), adjustable="box")
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(6))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):.2f}°{'E' if value >= 0 else 'W'}"))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):.2f}°{'N' if value >= 0 else 'S'}"))
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        axis.tick_params(labelsize=8, colors="#435b68")
        axis.grid(alpha=.13, color="#385563", zorder=1)
        for spine in axis.spines.values():
            spine.set_color("#b8c6cd")
    west, south, east, north = np.array([p.bounds for p in areas.values()]).T
    axes[1].set_xlim(min(west) - .10, max(east) + .095)
    axes[1].set_ylim(min(south) - .075, max(north) + .070)
    all_x = [value[0] for _, a, b in points for value in (a, b)]
    all_y = [value[1] for _, a, b in points for value in (a, b)]
    axes[0].set_xlim(min(*all_x, *west) - .105, max(*all_x, *east) + .105)
    axes[0].set_ylim(min(*all_y, *south) - .072, max(*all_y, *north) + .063)
    legend = [
        Patch(facecolor=area_fill, edgecolor=area_line, label="Banchi polygon"),
        Line2D([], [], marker=".", color=unchanged, linestyle="none", label="Active, unchanged"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=adjusted, color=adjusted,
               label="Adjusted location and move"),
        Line2D([], [], marker="s", markerfacecolor="none", color=inactive, linestyle="none", label="Inactive final location"),
        Line2D([], [], marker="x", color=outside, linestyle="none", label="Possible source error"),
    ]
    if avoid.intersection(areas):
        legend.insert(1, Patch(facecolor="#dddbe4", edgecolor="#685e7a", label="Excluded polygon"))
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(.53, .067), ncol=len(legend),
                  frameon=False, fontsize=9, columnspacing=1.6)
    figure.text(.085, .044, "WGS 84 latitude and longitude · Coastline from WaCoMM water mask", color="#435b68", fontsize=8.5)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excel", nargs="+", type=Path, required=True, help="Excel files or folders containing .xls and .xlsx files")
    parser.add_argument("--wacomm", required=True, help="WaCoMM d03 history URL, file URI, or path template")
    parser.add_argument("--areas", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("bivalve_lab_samples.csv"))
    parser.add_argument("--map", type=Path, help="Optional output PNG path")
    parser.add_argument("--min-depth", type=float, default=7.5, help="Minimum WaCoMM cell depth in meters (default 7.5)")
    parser.add_argument("--max-boundary-tolerance", "--boundary-tolerance", type=float, default=25,
                        help="Distance in meters for a unique nearby area (default 25)")
    parser.add_argument("--avoid", nargs="*", default=["1500034"],
                        help="Area CODICE values to exclude (default 1500034). Pass --avoid with no values to include all areas.")
    parser.add_argument("--max-distance", type=float, default=1000, help="Maximum source-to-nearest-area distance in meters (default 1000)")
    parser.add_argument("--timezone", default="Europe/Rome")
    parser.add_argument("--soffice", default=shutil.which("soffice") or "soffice")
    runtime_node = RUNTIME / "node/bin/node"
    parser.add_argument("--node", default=str(runtime_node) if runtime_node.exists() else "node")
    parser.add_argument("--artifact-modules", type=Path, help="node_modules directory containing @oai/artifact-tool")
    parser.add_argument("--preview-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not isfinite(args.min_depth) or args.min_depth <= 0:
        parser.error("--min-depth must be finite and positive")
    if not isfinite(args.max_boundary_tolerance) or args.max_boundary_tolerance < 0:
        parser.error("--max-boundary-tolerance must be finite and nonnegative")
    if not isfinite(args.max_distance) or args.max_distance < 0:
        parser.error("--max-distance must be finite and nonnegative")
    sources = set()
    for item in args.excel:
        candidates = item.iterdir() if item.is_dir() else [item]
        sources.update(path.resolve() for path in candidates if path.is_file() and path.suffix.lower() in {".xls", ".xlsx"}
                       and not path.name.startswith("~$") and path.resolve() != args.output.resolve())
    sources = sorted(sources)
    if not sources or len({path.name for path in sources}) != len(sources):
        parser.error("Provide Excel inputs with distinct filenames")
    if args.output.suffix.lower() not in {".xlsx", ".csv"} or args.map and args.map.suffix.lower() != ".png":
        parser.error("Use .xlsx or .csv for --output and .png for --map")
    avoid = set(args.avoid)
    with TemporaryDirectory(prefix="prepare-samples-") as temporary:
        scratch = Path(temporary)
        records = list(load_records(sources, scratch, args.soffice))
        areas = area_polygons(args.areas)
        zone = ZoneInfo(args.timezone)
        by_hour = defaultdict(set)
        for record in records:
            by_hour[datetime.fromisoformat(iso_utc(record.date_time, zone))].add(record.position)
        locations = {}
        history_checks = []
        map_grid = None
        eligible_areas = {}
        for index, (hour, positions) in enumerate(sorted(by_hour.items()), 1):
            location = history_location(args.wacomm, hour)
            try:
                grid = WaCommGrid(location, hour, args.min_depth, areas)
            except FileNotFoundError:
                matches = missing_locations(positions, areas, location)
                status = "missing; samples inactive"
            else:
                if map_grid is None:
                    map_grid = grid
                eligible_areas[hour.isoformat(timespec="seconds").replace("+00:00", "Z")] = {
                    code for code, cells in grid.area_cells.items() if len(cells)}
                matches = locate(positions, grid, areas, args.min_depth,
                                 args.max_boundary_tolerance, args.max_distance)
                status = "checked"
            history_checks.append({"hour": hour.isoformat(), "file": str(location),
                                   "status": status, "source_positions": len(positions)})
            locations.update({(position, hour.isoformat(timespec="seconds").replace("+00:00", "Z")): match
                              for position, match in matches.items()})
            print(f"WaCoMM history {index}/{len(by_hour)}: {hour.isoformat()} {status}", flush=True)
        excluded = omitted_locations(locations, areas, avoid)
        tables, mapped, statistics = make_tables(records, locations, excluded, [s.name for s in sources], args.wacomm,
                                                  args.areas.name, zone, args.min_depth,
                                                  args.max_boundary_tolerance, args.max_distance, avoid)
        if args.output.suffix.lower() == ".csv":
            workbook = scratch / "samples.csv"
            with workbook.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(tables["samples"])
            with workbook.open(encoding="utf-8", newline="") as stream:
                actual = list(csv.reader(stream))
            expected = [["" if v is None else str(v) for v in row] for row in tables["samples"]]
            if actual != expected:
                raise ValueError("CSV rows differ from checked WaCoMM samples")
        else:
            workbook = export_workbook(tables, scratch, args)
            verify_workbook(workbook, tables, locations, areas, args.min_depth, args.max_boundary_tolerance,
                            args.max_distance, avoid, eligible_areas)
        if args.map:
            png = scratch / "map.png"
            plot_locations(png, mapped, areas, map_grid, args.min_depth, avoid)
            args.map.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(png, args.map)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workbook, args.output)
        if args.output.suffix.lower() == ".csv":
            args.output.with_suffix(".provenance.json").write_text(
                json.dumps({"source_files": [str(s) for s in sources], "wacomm": args.wacomm,
                            "csv_sha256": hashlib.sha256(workbook.read_bytes()).hexdigest(),
                            "depth_variable": "h", "history_checks": history_checks,
                            "statistics": statistics, "tables": tables},
                           indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
