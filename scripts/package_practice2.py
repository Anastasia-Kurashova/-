#!/usr/bin/env python3
"""Create a GitHub-web-upload-ready archive; no virtualenv or caches."""
from pathlib import Path
import zipfile, json
root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'results/comparison.json').read_text())
if any(r['sr'] is None or r['mean_reward'] is None for r in rows):raise SystemExit('Not all experiments are complete')
files=[]
for pat in ('*.py','*.md','*.ipynb','environment/*','scripts/*','tests/*','results/*'):
 files.extend(p for p in root.glob(pat) if p.is_file())
for row in rows:
 ckpt=root/row['checkpoint']; files.append(ckpt)
 for p in ckpt.parent.iterdir():
  if p.is_file() and (p.suffix in ('.json','.log','.mp4') or p.name.startswith('events.out.')):files.append(p)
files=sorted(set(files));out=root.parent/'PhysicalAI_Practice2.zip'
assert len(files)<100, len(files)
for p in files:assert p.stat().st_size<=25*1024**2, p
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,'Practice2/'+str(p.relative_to(root)))
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(out,len(files),out.stat().st_size)
