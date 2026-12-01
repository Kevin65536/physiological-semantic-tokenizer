"""Receive only registered OSF visuomotor members and qualify stimulus timing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from zipfile import crc32

import requests
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data.dlr_release import RemoteZip
from src.data.registry import get_dataset_registration, require_dataset_loader
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'experiments/configs/physiology_semantic_tokenizer/open_visuomotor_timing_pilot_v1.yaml'
CONFIG_SHA = 'feccf4f8614ddd5a9411a982a602c90aba762889a073d4a752ac4c3d9509611f'
FILES = {'sub1.cdt.ceo', 'sub1.cdt.dpa', 'sub1_P1.csv', 'sub1_P2.csv', 'sub1.mat'}


def plan():
    if file_sha256(CONFIG) != CONFIG_SHA:
        raise ValueError("first visuomotor source pilot contract changed")
    cfg = yaml.safe_load(CONFIG.read_text())
    reg = get_dataset_registration(cfg['dataset'])
    require_dataset_loader(cfg['dataset'], interface='pilot_native')
    if (reg.default_root != cfg['data_root'] or set(cfg['standalone']) |
            {name for a in cfg['archives'].values() for name in a['members']} != FILES):
        raise ValueError("visuomotor pilot does not match registered acquisition")
    return cfg, ROOT / cfg['data_root'] / 'sub1', ROOT / cfg['output']


def _fetch(url, size, *, start=None, stop=None, expected_etag=None):
    headers = {'Accept-Encoding': 'identity'}
    ranged = start is not None
    if ranged:
        headers['Range'] = f'bytes={start}-{stop}'
    length = stop - start + 1 if ranged else size
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 50)) as response:
                response.raise_for_status()
                tag = response.headers.get('ETag')
                if (response.status_code != (206 if ranged else 200) or
                        (ranged and response.headers.get('Content-Range') != f'bytes {start}-{stop}/{size}')
                        or (expected_etag is not None and tag != expected_etag)):
                    raise ValueError("OSF response exceeds its pinned object or range")
                data = response.raw.read(length + 1)
                if len(data) != length:
                    raise OSError("truncated OSF source transfer")
                return data, dict(etag=tag, bytes=length, range=[start, stop] if ranged else None)
        except (requests.ConnectionError, requests.Timeout, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def receive(cfg, data_root, out):
    data_root.mkdir(exist_ok=True, parents=True)
    def keep(name, spec, download):
        path = data_root / name
        if path.exists():
            payload = path.read_bytes()
        else:
            payload = download()
        wanted = spec.get('original', spec.get('size'))
        digest = sha256(payload).hexdigest()
        if (len(payload) != wanted or ('crc' in spec and crc32(payload) != spec['crc'])
                or ('sha256' in spec and digest != spec['sha256'])):
            raise ValueError(f"selected OSF member identity changed: {name}")
        if not path.exists():
            tmp = path.with_suffix(path.suffix + '.partial')
            tmp.write_bytes(payload)
            tmp.replace(path)
        print(f"Verified {name} ({len(payload)} bytes)", flush=True)
        return name, dict(bytes=len(payload), sha256=digest)

    def archive_job(spec):
        src = RemoteZip.open(spec['url'], spec['size'], 100_000, fetch=_fetch)
        if src.etag != spec['etag']:
            raise ValueError("OSF archive revision changed")
        result = {}
        for name, entry in spec['members'].items():
            def download():
                return src.member(name, entry['compressed'], entry['original'], fetch=_fetch)[0]
            key, value = keep(name, entry, download)
            result[key] = value
        return result

    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(archive_job, spec) for spec in cfg['archives'].values()]
        records = dict(keep(n, s, lambda: _fetch(s['url'], s['size'])[0]) for n, s in cfg['standalone'].items())
        for job in jobs:
            records.update(job.result())
    if set(records) != FILES:
        raise ValueError("incomplete selected visuomotor intake")
    atomic_json(out / 'source_manifest_local.json', dict(status='complete', contract=CONFIG_SHA, files=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('intake', 'audit', 'qualify'))
    args = parser.parse_args()
    cfg, folder, out = plan()
    with owner_lock(out):
        if args.stage == 'intake':
            receive(cfg, folder, out)
        else:
            from src.data.visuomotor import load_visuomotor_pilot, qualify_joystick_response
            if args.stage == 'audit':
                report = load_visuomotor_pilot(folder, out, CONFIG_SHA)
                path = out / 'summary_public.json'
            else:
                report = qualify_joystick_response(folder, out, CONFIG.with_name('open_visuomotor_latency_v1.yaml'))
                path = out / 'response_qualification_public.json'
            if path.exists() and json.loads(path.read_text()) != report:
                raise ValueError("technical audit differs from the retained result")
            atomic_json(path, report)


if __name__ == '__main__':
    main()
