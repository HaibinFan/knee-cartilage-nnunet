"""Pinned, SHA-256-verified official archives. Run on a permitted download node."""
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

REVISION = 'd2af7abff1e9bb85212bdd70e11d60bbb21939fa'
BASE = f'https://huggingface.co/datasets/YongchengYAO/OAIZIB-CM/resolve/{REVISION}'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--metadata-only', action='store_true')
    p.add_argument('--include-template', action='store_true')
    p.add_argument('--root', type=Path, default=Path('data'))
    a = p.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'docs' / 'source_manifest.json').read_text())
    files = ['info.zip'] if a.metadata_only else ['info.zip', 'imagesTr.zip', 'labelsTr.zip', 'imagesTs.zip', 'labelsTs.zip']
    if a.include_template:
        files.append('template_atlas.zip')
    archive_dir, output = a.root / 'downloads', a.root / 'source'
    archive_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    for name in files:
        dest = archive_dir / name
        spec = next(x for x in manifest if x['path'] == name)
        expected = spec['lfs']['oid']
        if not dest.exists() or digest(dest) != expected:
            temp = dest.with_suffix('.part')
            print(f'Downloading {name}: {spec["size"] / 1e9:.3f} GB', flush=True)
            with urllib.request.urlopen(f'{BASE}/{name}', timeout=180) as response, temp.open('wb') as f:
                received, last = 0, time.monotonic()
                for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                    f.write(block)
                    received += len(block)
                    if time.monotonic() - last > 15:
                        print(f'{name}: {received / 1e9:.2f}/{spec["size"] / 1e9:.2f} GB', flush=True)
                        last = time.monotonic()
            print(f'Checking SHA-256: {name}', flush=True)
            if digest(temp) != expected:
                raise ValueError(f'Checksum failure: {name}')
            temp.replace(dest)
        print(f'Extracting {name}', flush=True)
        with zipfile.ZipFile(dest) as archive:
            for member in archive.infolist():
                if not (output / member.filename).resolve().is_relative_to(output.resolve()):
                    raise ValueError('Unsafe archive path')
            archive.extractall(output)
        print(f'Verified and extracted {name}', flush=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'docs/source_manifest.json', a.root / 'source_manifest.json')
    (a.root / 'DOWNLOAD_COMPLETE.json').write_text(json.dumps({
        'repository': 'YongchengYAO/OAIZIB-CM', 'revision': REVISION,
        'archives': files, 'sha256_verified': True, 'extracted': True}, indent=2) + '\n')

if __name__ == '__main__':
    main()
