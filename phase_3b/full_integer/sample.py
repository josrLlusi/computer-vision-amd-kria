"""Choose distinct COCO val2017 images before inference. Supports a partial local ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

D = Path(__file__).resolve().parent
DEFAULT = Path.home()/'project_comvis/datasets/coco'
CATEGORIES = ('person','bicycle','car','airplane','train','boat','traffic light','bird','cat','dog',
              'elephant','giraffe','skis','surfboard','pizza','chair','bed','laptop','sink','clock')


def entries(path):
    # COCO's ZIP has sizes/CRC in each local header. Never extract paths from the file.
    with path.open('rb') as f:
        while True:
            header = f.read(30)
            if len(header)<30 or header[:4]!=b'PK\x03\x04':
                return
            _,_,flags,method,_,_,crc,size,length,n,m = struct.unpack('<4s5H3I2H',header)
            if flags & 9 or method not in (0,8):
                raise ValueError('Expected plain ZIP entries with inline sizes')
            name = f.read(n).decode()
            f.seek(m,1)
            if name.startswith('val2017/') and name.endswith('.jpg'):
                yield name.split('/')[-1],(f.tell(),size,length,method,crc)
            f.seek(size,1)


def photo(path,entry):
    offset,size,length,method,crc = entry
    with path.open('rb') as f:
        f.seek(offset)
        buf = f.read(size)
    assert len(buf)==size
    raw = zlib.decompress(buf,-15) if method==8 else buf
    assert len(raw)==length and zlib.crc32(raw)==crc and raw.startswith(b'\xff\xd8')
    return raw


def archive(root):
    return max((root/'images').glob('*val2017.zip*'),key=lambda p:p.stat().st_size)


def select(root):
    meta = json.loads((root/'annotations/instances_val2017.json').read_text())
    labels = {c['id']:c['name'] for c in meta['categories']}
    tags = {}
    for item in meta['annotations']:
        if not item['iscrowd']:
            tags.setdefault(item['image_id'],set()).add(labels[item['category_id']])
    path = archive(root)
    pending = list(CATEGORIES)
    records = []
    for name,entry in entries(path):
        present = tags.get(int(name[:-4]),set())
        target = next((c for c in pending if c in present),None)
        if target is None:
            continue
        raw = photo(path,entry)
        pending.remove(target)
        records.append(dict(file=name,selection_category=target,sha256=hashlib.sha256(raw).hexdigest()))
        if not pending:
            break
    assert not pending and len({r['sha256'] for r in records})==20
    (D/'sample.json').write_text(json.dumps(records,indent=2)+'\n')


def images(root):
    records = json.loads((D/'sample.json').read_text())
    paths = [root/'images/val2017'/r['file'] for r in records]
    if not all(p.is_file() for p in paths):
        path = archive(root)
        needed = {p.name for p in paths}
        index = {name:entry for name,entry in entries(path) if name in needed}
    for record,p in zip(records,paths):
        raw = p.read_bytes() if p.is_file() else photo(path,index[p.name])
        assert hashlib.sha256(raw).hexdigest()==record['sha256']
        yield record,raw


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco',type=Path,default=DEFAULT)
    select(parser.parse_args().coco)
