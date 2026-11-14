from pathlib import Path
import requests,json,zipfile,io,hashlib
r=Path(__file__).resolve().parent
for repo in ['ImGDA','PALA']:
 if (r/(repo+'_version.json')).exists():continue
 meta=requests.get(f'https://api.github.com/repos/maxin88scu/{repo}/commits/main',timeout=30);meta.raise_for_status();commit=meta.json()['sha']
 z=requests.get(f'https://codeload.github.com/maxin88scu/{repo}/zip/{commit}',timeout=120);z.raise_for_status()
 (r/(repo+'_source.zip')).write_bytes(z.content)
 zf=zipfile.ZipFile(io.BytesIO(z.content));dest=(r/'reference').resolve()
 for name in zf.namelist():
  assert (dest/name).resolve().is_relative_to(dest)
 zf.extractall(dest)
 (r/(repo+'_version.json')).write_text(json.dumps(dict(repo='maxin88scu/'+repo,commit=commit,archive_sha256=hashlib.sha256(z.content).hexdigest()),indent=2),encoding='utf8')
 print(repo,commit,len(z.content),flush=True)
