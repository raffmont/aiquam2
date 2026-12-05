#!/usr/bin/env python3
"""Extract weather drivers and the operational AIQUAM++ class for every profile.

For each profile (laboratory sampling position and UTC hour t) this reads the
CCMMMA archives and writes one record with:

  rain_{H}h_{R}km   WRF rain (RAINC + RAINNC) over land cells within R km,
                    accumulated over the H hours before t (t-H .. t-1), mm, cell mean
  runoff_{H}h_{R}km WRF surface runoff (SFROFF) over the same land cells, mm
  sst_c             WRF sea-surface temperature at the nearest sea cell, hour t-1, deg C
  aiq3_class        the thesis model's operational class (aiq3 class_predict) at the
                    nearest valid cell within 2 km, hour t; null when unavailable

Only inputs available before the sample are used. WRF accumulations restart at
00 UTC each day; a window total is the sum of within-day differences, so the
23-24 UTC hour of each day is not counted (about 4% of rain). Every record
lists the hours whose files were missing.
"""
import argparse
import json
import math
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np

WINDOWS = (24, 72, 168)
RADII_KM = (10, 25)
RUNOFF_WINDOWS = (24, 72)


def archive_path(template, hour):
    name = template.replace('YYYYMMDDZHH00', f'{hour:%Y%m%dZ%H}00')
    return Path(name.replace('YYYY', f'{hour:%Y}').replace('MM', f'{hour:%m}').replace('DD', f'{hour:%d}'))


def haversine_km(lat0, lon0, lat, lon):
    p0, p = math.radians(lat0), np.radians(lat)
    a = np.sin((p - p0) / 2) ** 2 + math.cos(p0) * np.cos(p) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def day_segments(t, hours):
    """Split hours t-hours .. t-1 into (end_hour, start_hour_or_None) pairs within one UTC day.

    The window total is sum(acc(end) - acc(start)), with acc(start) = 0 when the
    segment begins at 00 UTC (start is None)."""
    first, last = t - timedelta(hours=hours), t - timedelta(hours=1)
    segments, cursor = [], first
    while cursor <= last:
        day_end = cursor.replace(hour=23)
        end = min(day_end, last)
        start = None if cursor.hour == 0 else cursor - timedelta(hours=1)
        segments.append((end, start))
        cursor = end + timedelta(hours=1)
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--wrf', default='/storage/ccmmma/prometeo/data/opendap/wrf5/d03/history/YYYY/MM/DD/'
                                        'wrf5_d03_YYYYMMDDZHH00.nc')
    parser.add_argument('--aiq3', default='/storage/ccmmma/prometeo/data/opendap/aiq3/d03/archive/YYYY/MM/DD/'
                                         'aiq3_d03_YYYYMMDDZHH00.nc')
    parser.add_argument('--output', type=Path, default=Path('data/outputs/drivers-2021-2024/drivers.json'))
    args = parser.parse_args()

    samples = []
    for path in sorted(args.dataset.glob('*.json')):
        record = json.loads(path.read_text())
        position = record['original_position']
        samples.append({'ID': record['ID'], 'DATE_TIME': record['DATE_TIME'],
                        'lat': position['latitude'], 'lon': position['longitude'],
                        't': datetime.fromisoformat(record['DATE_TIME']).astimezone(UTC)})
    print(f'{len(samples)} profiles', flush=True)

    # Grid geometry from any available WRF file.
    probe = next(archive_path(args.wrf, s['t']) for s in samples if archive_path(args.wrf, s['t']).is_file())
    with netCDF4.Dataset(probe) as grid:
        lat, lon = grid['XLAT'][0].filled(np.nan), grid['XLONG'][0].filled(np.nan)
        land = grid['LANDMASK'][0].filled(0) == 1
    land_cells, sea_cell = {}, {}
    for i, s in enumerate(samples):
        distance = haversine_km(s['lat'], s['lon'], lat, lon)
        for radius in RADII_KM:
            land_cells[i, radius] = np.flatnonzero((distance <= radius) & land)
        sea = np.where(land, np.inf, distance)
        sea_cell[i] = np.unravel_index(np.argmin(sea), sea.shape)

    # Plan every file read: (file hour) -> list of (sample, variable, sign, key).
    plan = defaultdict(list)
    for i, s in enumerate(samples):
        for variable, windows in (('rain', WINDOWS), ('runoff', RUNOFF_WINDOWS)):
            for hours in windows:
                for end, start in day_segments(s['t'], hours):
                    plan[end].append((i, variable, +1, hours))
                    if start is not None:
                        plan[start].append((i, variable, -1, hours))
        plan[s['t'] - timedelta(hours=1)].append((i, 'sst', +1, None))

    totals = defaultdict(float)
    missing = defaultdict(set)
    sst = {}
    for number, (hour, uses) in enumerate(sorted(plan.items()), 1):
        path = archive_path(args.wrf, hour)
        try:
            with netCDF4.Dataset(path) as ds:
                rain = (ds['RAINC'][0] + ds['RAINNC'][0]).filled(np.nan).ravel()
                runoff = ds['SFROFF'][0].filled(np.nan).ravel()
                surface = ds['SST'][0].filled(np.nan)
        except (OSError, KeyError, IndexError) as exc:
            for i, variable, _, hours in uses:
                missing[i].add(hour.isoformat())
            if number % 200 == 0 or isinstance(exc, KeyError):
                print(f'missing/invalid {path}: {exc}', flush=True)
            continue
        for i, variable, sign, hours in uses:
            if variable == 'sst':
                value = float(surface[sea_cell[i]])
                sst[i] = value - 273.15 if np.isfinite(value) and value > 200 else None
                continue
            field = rain if variable == 'rain' else runoff
            radii = RADII_KM if variable == 'rain' else (10,)
            for radius in radii:
                cells = land_cells[i, radius]
                if len(cells):
                    totals[i, variable, hours, radius] += sign * float(np.nanmean(field[cells]))
        if number % 500 == 0:
            print(f'WRF files {number}/{len(plan)}', flush=True)

    # Operational AIQUAM++ class at the sampling hour.
    aiq3 = {}
    by_hour = defaultdict(list)
    for i, s in enumerate(samples):
        by_hour[s['t']].append(i)
    for hour, members in sorted(by_hour.items()):
        path = archive_path(args.aiq3, hour)
        if not path.is_file():
            continue
        with netCDF4.Dataset(path) as ds:
            alat, alon = ds['latitude'][:].filled(np.nan), ds['longitude'][:].filled(np.nan)
            classes = ds['class_predict'][0]
            valid = np.argwhere(~np.ma.getmaskarray(classes) & (np.ma.filled(classes, -1) >= 0))
            if not len(valid):
                continue
            vlat, vlon = alat[valid[:, 0]], alon[valid[:, 1]]
            for i in members:
                distance = haversine_km(samples[i]['lat'], samples[i]['lon'], vlat, vlon)
                best = int(np.argmin(distance))
                if distance[best] <= 2.0:
                    aiq3[i] = {'class': int(classes[tuple(valid[best])]), 'distance_km': float(distance[best])}

    records = []
    for i, s in enumerate(samples):
        row = {'ID': s['ID'], 'DATE_TIME': s['DATE_TIME'], 'latitude': s['lat'], 'longitude': s['lon']}
        complete = not missing[i]
        for hours in WINDOWS:
            for radius in RADII_KM:
                key = (i, 'rain', hours, radius)
                row[f'rain_{hours}h_{radius}km'] = (max(0.0, totals[key]) if complete and len(land_cells[i, radius])
                                                    else None)
        for hours in RUNOFF_WINDOWS:
            key = (i, 'runoff', hours, 10)
            row[f'runoff_{hours}h_10km'] = max(0.0, totals[key]) if complete and len(land_cells[i, 10]) else None
        row['sst_c'] = sst.get(i)
        row['aiq3_class'] = aiq3.get(i, {}).get('class')
        row['aiq3_distance_km'] = aiq3.get(i, {}).get('distance_km')
        row['land_cells_10km'] = len(land_cells[i, 10])
        row['missing_wrf_hours'] = sorted(missing[i])
        records.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {'description': __doc__.strip().splitlines()[0], 'wrf': args.wrf, 'aiq3': args.aiq3,
            'created_utc': datetime.now(UTC).isoformat(timespec='seconds'), 'records': records}
    args.output.write_text(json.dumps(meta, indent=1) + '\n')
    complete = sum(1 for r in records if not r['missing_wrf_hours'])
    print(f'{len(records)} records, {complete} with complete WRF windows, '
          f'{sum(r["aiq3_class"] is not None for r in records)} with an aiq3 class -> {args.output}')


if __name__ == '__main__':
    main()
