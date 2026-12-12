"""Download and verify a canonical Bybit Spot minute snapshot."""
import argparse
import csv
import hashlib
import json
import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

START = int(datetime.fromisoformat('2025-12-01T00:00:00+00:00').timestamp())
END = int(datetime.fromisoformat('2026-12-01T00:00:00+00:00').timestamp())
COUNT = (END - START) // 60
RECORD = struct.Struct('<7d')
FULL_SHA = '3f8972c0ccfed7757613fd03bdee13f6029997760facb604c08e6e94198b57d4'
OHLC_SHA = '5f439121e95d8a046843bc129f66851cc6ef65e37ddc0c3c0fca92badbfe56c0'
FIELDS = ('timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover')


def verify(path):
    raw = path.read_bytes()
    if len(raw) != COUNT * RECORD.size:
        raise ValueError(f'Expected {COUNT * RECORD.size} bytes, found {len(raw)}')
    ohlc_hash = hashlib.sha256()
    for index, (stamp, op, hi, lo, close, volume, turnover) in enumerate(RECORD.iter_unpack(raw)):
        expected = START + 60 * index
        if stamp != expected:
            raise ValueError(f'Row {index}: expected open time {expected}, got {stamp}')
        if not all(map(math.isfinite, (op, hi, lo, close, volume, turnover))):
            raise ValueError(f'Non-finite value at {expected}')
        if not (0 < lo <= min(op, close) <= max(op, close) <= hi and volume >= 0 and turnover >= 0):
            raise ValueError(f'Invalid OHLC or volume at {expected}')
        prices = op, hi, lo, close
        ticks = tuple(round(price * 100) for price in prices)
        if any(tick / 100 != price for tick, price in zip(ticks, prices)):
            raise ValueError(f'Non-cent OHLC at {expected}: {prices}')
        ohlc_hash.update(struct.pack('<4I', *ticks))
    sha, ohlc = hashlib.sha256(raw).hexdigest(), ohlc_hash.hexdigest()
    return dict(rows=COUNT, bytes=len(raw), start=START, endExclusive=END, gaps=0, duplicates=0,
                sha256=sha, ohlcCentsSha256=ohlc, matches=sha == FULL_SHA and ohlc == OHLC_SHA)


def fetch_page(api, start):
    end = min(start + 1000 * 60, END)
    query = urlencode(dict(category='spot', symbol='BTCUSDT', interval=1,
                           start=start * 1000, end=end * 1000 - 1, limit=1000))
    for attempt in range(5):
        try:
            with urlopen(f'{api.rstrip("/")}/v5/market/kline?{query}', timeout=25) as response:
                payload = json.load(response)
            if payload['retCode'] != 0:
                raise ValueError(f"Bybit {payload['retCode']}: {payload['retMsg']}")
            body = payload['result']
            if (body['category'], body['symbol']) != ('spot', 'BTCUSDT'):
                raise ValueError('Unexpected Bybit market')
            rows = sorted(body['list'], key=lambda row: int(row[0]))
            times = [int(row[0]) for row in rows]
            if times != list(range(start * 1000, end * 1000, 60_000)):
                raise ValueError(f'Incomplete or duplicate Bybit page {start}–{end}')
            return b''.join(RECORD.pack(int(row[0]) // 1000, *map(float, row[1:])) for row in rows)
        except (OSError, ValueError) as error:
            if attempt == 4:
                raise RuntimeError(f'Bybit page starting at {start} failed') from error
            time.sleep(2 ** attempt)


def diff(reference, actual, output):
    counts = dict.fromkeys(FIELDS, 0)
    with output.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['timestamp', 'field', 'reference', 'download'])
        for old, new in zip(RECORD.iter_unpack(reference.read_bytes()),
                            RECORD.iter_unpack(actual.read_bytes()), strict=True):
            for field, before, after in zip(FIELDS, old, new):
                if struct.pack('<d', before) != struct.pack('<d', after):
                    counts[field] += 1
                    writer.writerow([int(old[0]), field, repr(before), repr(after)])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/history.bin'))
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--api', default='https://api.bybit.com')
    args = parser.parse_args()
    path = args.output
    if args.reference and not verify(args.reference)['matches']:
        parser.error('--reference must match the published snapshot')
    if not args.verify_only:
        if path.exists():
            parser.error('Output exists. Choose a new path for a fresh download.')
        if time.time() < END:
            parser.error('The interval has not closed')
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix('.partial')
        with partial.open('wb') as file, ThreadPoolExecutor(max_workers=4) as pool:
            for page in pool.map(lambda stamp: fetch_page(args.api, stamp), range(START, END, 60_000)):
                file.write(page)
        verify(partial)
        partial.replace(path)
    metadata = verify(path)
    if not metadata['matches'] and args.reference:
        output = path.with_suffix('.diff.csv')
        metadata.update(differences=diff(args.reference, path, output), diffFile=str(output))
    print(json.dumps(metadata, indent=2))
    if not metadata['matches']:
        raise SystemExit('Snapshot hash mismatch. Use --reference for field-by-field differences.')


if __name__ == '__main__':
    main()
