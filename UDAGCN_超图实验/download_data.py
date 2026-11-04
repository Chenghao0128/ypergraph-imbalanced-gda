from pathlib import Path
import requests
p=Path(__file__).parent/'data_download'
p.mkdir(exist_ok=True)
u='https://drive.usercontent.google.com/download?id=1DzQ3QN9yjQxU4vtYkXyCiJKFw7oCCPSM&export=download&confirm=t'
r=requests.get(u,timeout=120);r.raise_for_status()
f=p/'udagcn_data_download';f.write_bytes(r.content)
print(r.status_code,r.headers.get('content-type'),len(r.content),r.headers.get('content-disposition'))
if len(r.content)<10000:print(r.text[:300])
