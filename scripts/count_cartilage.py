"""Audit original NIfTI-1 label archives without image downloads; labels 2/4/5 are cartilage."""
import gzip,zipfile,struct,json,hashlib,csv,argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--archives',type=Path,default=Path('data/downloads'))
p.add_argument('--splits',type=Path,default=Path('reports/splits_final.json'))
p.add_argument('--output',type=Path,default=Path('reports/composition_recomputed'))
args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
base=Path(__file__).resolve().parents[1];rows=[]
manifest=json.loads((base/'docs/source_manifest.json').read_text())
splits=json.loads(args.splits.read_text())[0]
for part in ['Tr','Ts']:
 zpath=args.archives/f'labels{part}.zip'
 checksum=hashlib.sha256(zpath.read_bytes()).hexdigest()
 assert checksum==next(x['lfs']['oid'] for x in manifest if x['path']==zpath.name), 'Archive checksum mismatch'
 print('sha256',zpath.name,checksum,flush=True)
 with zipfile.ZipFile(zpath) as z:
  members=[n for n in z.namelist() if n.endswith('.nii.gz') and not n.startswith('__MACOSX')]
  for n in members:
   raw=gzip.decompress(z.read(n));e='<' if struct.unpack('<i',raw[:4])[0]==348 else '>'
   dims=struct.unpack(e+'8h',raw[40:56]);dt=struct.unpack(e+'h',raw[70:72])[0];off=int(struct.unpack(e+'f',raw[108:112])[0]);slope,inter=struct.unpack(e+'2f',raw[112:120]);assert slope in (0.,1.) and inter==0
   dtype={2:'u1',4:'i2',8:'i4',16:'f4',64:'f8',256:'i1',512:'u2',768:'u4'}[dt];a=np.frombuffer(raw,dtype=np.dtype(e+dtype),offset=off,count=int(np.prod(dims[1:4])))
   assert np.isin(a,[0,1,2,3,4,5]).all()
   counts=np.bincount(a.astype(np.int32),minlength=6);case=Path(n).name[:-7]
   assert part=='Ts' or case in splits['train'] or case in splits['val']
   split='test' if part=='Ts' else 'train' if case in splits['train'] else 'val'
   rows.append(dict(case_id=case,split=split,total=int(a.size),femoral=int(counts[2]),medial=int(counts[4]),lateral=int(counts[5])))
   if len(rows)%50==0: print(len(rows),flush=True)
assert len(rows)==507 and len({r['case_id'] for r in rows})==507
out={}
for split in ['train','val','test','all']:
 r=[r for r in rows if split=='all' or r['split']==split];c=np.array([[x[k] for k in ['femoral','medial','lateral']] for x in r]);tot=sum(x['total'] for x in r)
 out[split]={'n':len(r),'counts':c.sum(0).tolist(),'cartilage_percent':(c.sum(0)/c.sum()*100).tolist(),'all_voxel_percent':(c.sum(0)/tot*100).tolist(),'present_cases':(c>0).sum(0).tolist(),'total_voxels':tot}
(args.output/'cartilage_composition.json').write_text(json.dumps(out,indent=2))
with (args.output/'cartilage_counts.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(out,indent=2))
