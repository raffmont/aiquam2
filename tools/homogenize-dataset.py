#!/usr/bin/env python3
"""Homogenize laboratory reporting and assign the legal classification class per sample.

1. Reporting floor. Until 2022 and again in 2024 the laboratory reported a
   negative E. coli result as MPN 67. In 2023 (and in 15 earlier samples) a
   negative result appears as 18: "NEGATIVO" in the source sheets, which
   prepare-samples.py maps to 18, plus 4 numeric "18" results in 2021. To fit the
   latest labelling, every MPN of 18 becomes 67. The reported value is kept in
   MPN_REPORTED. Other values below 67 (1, 10, 20, 25, 45, 64) are genuine
   numeric reports and are not changed.

2. Legal class. Regulation (EU) 2019/627, Articles 53-55, classifies production
   areas by E. coli MPN per 100 g of flesh and intravalvular liquid:
       A  <= 230 (80% of samples; the remaining 20% <= 700)
       B  <= 4600 (90% of samples; the remaining 10% <= 46000)
       C  <= 46000 (all samples)
       above 46000: the area cannot be classified (harvesting prohibited)
   Each sample gets the class whose limit it meets, using inclusive limits:
   CLASS 0 = A, 1 = B, 2 = C, 3 = prohibited. CLASS_NAME holds the letter.
   LEGAL_TOLERANCE notes the bands the regulation tolerates for a minority of
   samples (A: 230-700; B: 4600-46000). create-dataset.py already stores this
   class; the stored CLASS must match it or the run stops. The homogenization in
   step 1 never changes the legal class, because 18 and 67 are both class A.

The source dataset is not modified. The new profiles are written to
--output/data, and a summary with every changed sample goes to
--output/homogenization.json.
"""
import argparse
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

REPORTED_FLOOR, HOMOGENIZED_FLOOR = 18.0, 67.0
LEGAL_UPPER_LIMITS = (230.0, 4600.0, 46000.0)
LEGAL_NAMES = ('A', 'B', 'C', 'prohibited')
SKIP = {'manifest.json', 'verification.json', 'download-checksums.json'}


def legal_class(mpn):
    """Inclusive upper limits: 230 is class A, 230.1 is class B."""
    return bisect_left(LEGAL_UPPER_LIMITS, mpn)


def tolerance(mpn):
    if 230 < mpn <= 700:
        return 'class A tolerance band (230-700), allowed in at most 20% of samples'
    if 4600 < mpn <= 46000:
        return 'class B tolerance band (4600-46000), allowed in at most 10% of samples'
    return None


def lab_status(provenance):
    """(ID, DATE_TIME, PARAMETER_ID) -> source RESULT_STATUS from prepare-samples provenance."""
    tables = json.loads(provenance.read_text())['tables']
    samples, sources = tables['samples'], tables['sources']
    s, r = samples[0], sources[0]
    key = [s.index(n) for n in ('ID', 'DATE_TIME', 'PARAMETER_ID')]
    status = r.index('RESULT_STATUS')
    return {tuple(row[k] for k in key): src[status] for row, src in zip(samples[1:], sources[1:], strict=True)}


def homogenize(record, statuses):
    reported = float(record['MPN'])
    mpn = HOMOGENIZED_FLOOR if reported == REPORTED_FLOOR else reported
    cls = legal_class(mpn)
    out = {}
    for key, value in record.items():
        if key == 'MPN':
            out['MPN'] = mpn
            out['MPN_REPORTED'] = reported
            out['MPN_HOMOGENIZED'] = mpn != reported
            out['LAB_RESULT_STATUS'] = statuses.get((record['ID'], record['DATE_TIME'], record['PARAMETER_ID']))
        elif key == 'CLASS':
            if value != legal_class(reported):
                raise ValueError(f"{record['ID']}: stored CLASS {value} is not the Reg. (EU) 2019/627 class of MPN {reported}")
            out['CLASS'] = cls
            out['CLASS_NAME'] = LEGAL_NAMES[cls]
            out['CLASS_SCHEME'] = 'Reg. (EU) 2019/627 Art. 53-55, per sample: A<=230, B<=4600, C<=46000, else prohibited'
            out['LEGAL_TOLERANCE'] = tolerance(mpn)
        elif key not in out:  # CLASS_NAME/CLASS_SCHEME were written with CLASS
            out[key] = value
    return out


def dumps(value):
    return json.dumps(value, indent=2, allow_nan=False) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--provenance', type=Path, default=Path(
        'data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.provenance.json'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/dataset-2021-2024-homogenized'))
    args = parser.parse_args()

    statuses = lab_status(args.provenance)
    target = args.output / 'data'
    target.mkdir(parents=True, exist_ok=True)
    changed, counts, source_hashes, output_hashes = [], Counter(), [], []
    for path in sorted(args.dataset.glob('*.json')):
        if path.name in SKIP:
            continue
        text = path.read_text()
        record = json.loads(text)
        if dumps(record) != text:
            raise ValueError(f'{path}: not in canonical form, refusing to rewrite')
        new = homogenize(record, statuses)
        if new['LAB_RESULT_STATUS'] is None:
            raise ValueError(f'{path}: no laboratory provenance row')
        text_out = dumps(new)
        (target / path.name).write_text(text_out)
        source_hashes.append(f'{path.name} {hashlib.sha256(text.encode()).hexdigest()}')
        output_hashes.append(f'{path.name} {hashlib.sha256(text_out.encode()).hexdigest()}')
        counts[new['CLASS_NAME']] += 1
        if new['MPN_HOMOGENIZED']:
            changed.append({'file': path.name, 'ID': new['ID'], 'DATE_TIME': new['DATE_TIME'],
                            'MPN_REPORTED': new['MPN_REPORTED'], 'MPN': new['MPN'],
                            'LAB_RESULT_STATUS': new['LAB_RESULT_STATUS']})
    fingerprint = lambda lines: hashlib.sha256('\n'.join(lines).encode()).hexdigest()
    summary = {
        'created_utc': datetime.now(UTC).isoformat(timespec='seconds'),
        'description': __doc__.strip(),
        'source_dataset': str(args.dataset), 'source_fingerprint_sha256': fingerprint(source_hashes),
        'output_fingerprint_sha256': fingerprint(output_hashes),
        'tool_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'samples': len(source_hashes),
        'mpn_changed_18_to_67': len(changed),
        'changed_by_status': dict(Counter(c['LAB_RESULT_STATUS'] for c in changed)),
        'changed_by_year': dict(sorted(Counter(c['DATE_TIME'][:4] for c in changed).items())),
        'legal_class_counts': {name: counts[name] for name in LEGAL_NAMES},
        'changed_samples': changed,
    }
    (args.output / 'homogenization.json').write_text(dumps(summary))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('changed_samples', 'description')}, indent=2))


if __name__ == '__main__':
    main()
