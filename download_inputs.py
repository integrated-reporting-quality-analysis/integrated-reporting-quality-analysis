"""Download private source material and verify its SHA-256 fingerprint.
This does not grant rights to redistribute any source. Academic-use only for the LM dictionary.
"""
import urllib.request, pathlib, csv, hashlib, concurrent.futures
ROOT=pathlib.Path(__file__).resolve().parent
dest=ROOT/'private/reports';dest.mkdir(parents=True,exist_ok=True)
def get(url,p,sha,limit):
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==sha:return 'already verified'
 req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
 with urllib.request.urlopen(req,timeout=90) as r:data=r.read(limit+1)
 if len(data)>limit:raise ValueError('file exceeds size limit')
 if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('version/hash differs: review before analysis')
 p.write_bytes(data);return 'verified'
def process(r):
 try:return r['report_id'],get(r['report_url'],dest/r['pdf_filename'],r['pdf_sha256'],150*1024*1024)
 except Exception as e:return r['report_id'],str(e)
rows=list(csv.DictReader(open(ROOT/'data/input_manifest.csv',encoding='utf-8-sig')))
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:results=list(ex.map(process,rows))
with open(ROOT/'private/download_log.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['report_id','status']);w.writerows(results)
print('Verified reports:',sum(s in ('verified','already verified') for _,s in results),'of',len(rows))
try:
 print('LM dictionary:',get('https://docs.google.com/spreadsheets/d/1P3KtWuDyQT2Eu_VwTU3D2sEeQxR9dWCS/export?format=csv',ROOT/'private/LM_dictionary.csv','147cb24a1687ccde60363a0fa29c62be4097debcc698c01a83e51bb8a176dbb3',20*1024*1024))
except Exception as e:print('LM dictionary needs manual retrieval/version review:',e)
