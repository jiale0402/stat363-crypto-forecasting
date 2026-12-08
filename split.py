"""Split the official train.csv by distinct timestamps and check every exported row."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ('train', 'validation', 'test')
HORIZON_SECONDS = 16 * 60
CHUNK_SIZE = 500_000


def utc(timestamp):
    return datetime.fromtimestamp(int(timestamp), timezone.utc).isoformat()


def inventory(source):
    # Count asset rows at each observed timestamp. Avoid a calendar assumption.
    parts = []
    last_time = None
    for data in pd.read_csv(source, usecols=['timestamp'], chunksize=CHUNK_SIZE):
        ts = data['timestamp']
        if not ts.is_monotonic_increasing or (last_time is not None and ts.iat[0] < last_time):
            raise ValueError('Expected the official train.csv in chronological order.')
        parts.append(ts.value_counts(sort=False))
        last_time = ts.iat[-1]
    counts = pd.concat(parts).groupby(level=0, sort=True).sum()
    n = len(counts)
    edges = [0, n // 2, 3 * n // 4, n]
    records = []
    for name, left, right in zip(NAMES, edges, edges[1:]):
        block = counts.iloc[left:right]
        purge = None if right == n else int(counts.index[right]) - HORIZON_SECONDS
        rows_before_purge = int(block.sum() if purge is None else block.loc[block.index < purge].sum())
        records.append(dict(name=name, start=int(block.index[0]), end=int(block.index[-1]),
                            minutes=len(block), rows=int(block.sum()), plain_rows=rows_before_purge,
                            purge_start=purge))
    return records


def rewrite_tail(line):
    # Preserve the price features and the original newline while blanking the label.
    body = line.rstrip(b'\r\n')
    prefix, label = body.rsplit(b',', 1)
    return prefix + b',' + line[len(body):], bool(label.strip())


def copy_rows(source, records, dest):
    with source.open('rb') as reader:
        header = reader.readline()
        if not header.startswith(b'timestamp,') or not header.rstrip().endswith(b',Target'):
            raise ValueError('Unexpected official CSV header.')
        for r in records:
            changed = 0
            fingerprint = hashlib.sha256()
            name = r['name'] + '.csv.gz'
            with (dest / name).open('wb') as raw, gzip.GzipFile(
                filename='', mode='wb', compresslevel=1, fileobj=raw, mtime=0
            ) as output:
                output.write(header)
                fingerprint.update(header)
                for count, mask in [(r['plain_rows'], False), (r['rows'] - r['plain_rows'], True)]:
                    while count:
                        size = min(count, 32000)
                        lines = [reader.readline() for _ in range(size)]
                        if not lines[-1]:
                            raise ValueError('Incomplete train.csv.')
                        if mask:
                            for i, line in enumerate(lines):
                                lines[i], nonempty = rewrite_tail(line)
                                changed += int(nonempty)
                        payload = b''.join(lines)
                        output.write(payload)
                        fingerprint.update(payload)
                        count -= size
            r.update(filename=name, labels_masked=changed, csv_sha256=fingerprint.hexdigest())
            print('Wrote', name, 'with', r['rows'], 'rows', flush=True)
        if reader.read(1):
            raise ValueError('Unexpected trailing records.')


def verify(path, record):
    columns = ['timestamp','Asset_ID','Target']
    total = valid = distinct = 0
    previous = None
    coins = set()
    with gzip.open(path, 'rb') as stream:
        for chunk in pd.read_csv(stream, chunksize=CHUNK_SIZE, usecols=columns):
            ts = chunk.timestamp
            if total == 0:
                assert int(ts.iat[0]) == record['start']
            assert ts.is_monotonic_increasing and (previous is None or ts.iat[0] >= previous)
            if record['purge_start'] is not None:
                assert chunk.loc[ts >= record['purge_start'], 'Target'].isna().all()
            distinct += ts.nunique() - int(previous == ts.iat[0])
            previous = ts.iat[-1]
            total += len(chunk)
            valid += int(chunk.Target.notna().sum())
            coins.update(chunk.Asset_ID.unique())
    assert total == record['rows'] and distinct == record['minutes']
    assert previous == record['end'] and coins == set(range(14))
    record.update(labeled_rows=valid, asset_count=len(coins), start_utc=utc(record['start']),
                  end_utc=utc(record['end']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Choose a new output directory: {args.output}')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    records = inventory(args.source)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp) / 'split'
        dest.mkdir()
        copy_rows(args.source, records, dest)
        for record in records:
            verify(dest / record['filename'], record)
        assert all(a['end'] < b['start'] for a,b in zip(records, records[1:]))
        manifest = dict(source=args.source.name, basis='all distinct observed minute timestamps in ascending order',
                        ratios=[0.5,0.25,0.25], label_horizon_minutes=16, periods=records)
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2) + '\n')
        shutil.copyfile(__file__, dest/'split.py')
        os.rename(dest, args.output)


if __name__ == '__main__':
    main()
