"""Fetch only case 001 from pinned ZIPs using HTTP ranges; ZIP CRC is verified.

This is a QC sample, not a training dataset. Full downloads use SHA-256 checks.
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from download import BASE
from common import save_json

class RemoteZip(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0: raise ValueError('Negative position')
        return self.position
    def read(self, size=-1):
        if size < 0: size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0: return b''
        start, end = self.position, self.position + size - 1
        # Unique query prevents intermediaries from caching a different range.
        req = urllib.request.Request(f'{self.url}?range_start={start}&range_end={end}',
                                     headers={'Range': f'bytes={start}-{end}'})
        with urllib.request.urlopen(req, timeout=180) as response:
            if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                raise ValueError('Server does not honor byte ranges; refusing full archive download')
            data = response.read(size + 1)
        if len(data) != size: raise ValueError('Truncated range')
        self.position += len(data)
        return data

def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'docs/source_manifest.json').read_text())
    records = []
    for archive, filename in [('imagesTr.zip', 'oaizib_001_0000.nii.gz'), ('labelsTr.zip', 'oaizib_001.nii.gz')]:
        spec = next(x for x in manifest if x['path'] == archive)
        folder = archive[:-4]
        target = root / 'data/sample' / folder / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RemoteZip(f'{BASE}/{archive}', spec['size'])) as z:
            members = [x for x in z.infolist() if Path(x.filename).name == filename]
            if len(members) != 1: raise ValueError('Expected one matching member')
            member = members[0]
            payload = z.read(member)  # ZipFile checks member CRC.
            target.write_bytes(payload)
            records.append({'archive': archive, 'member': member.filename, 'bytes': len(payload), 'crc32': member.CRC})
        print(f'Downloaded QC sample: {target}', flush=True)
    save_json(root / 'reports/sample_provenance.json', {'base_url': BASE, 'members': records})

if __name__ == '__main__':
    main()
