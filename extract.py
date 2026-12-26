"""Reproducible corpus audit/extraction; execute from this project's directory.
Raw report PDFs and LM dictionary are private inputs, never shipped in result archive.
"""
from pathlib import Path
import csv,re,hashlib,collections,math,unicodedata,os,sys,json,concurrent.futures
import fitz
ROOT=Path(__file__).resolve().parent
PDFROOT=Path(os.environ.get('REPORT_PDF_DIR',str(ROOT/'private/reports')))
DICT=ROOT/'private/LM_dictionary.csv'
MANIFEST=ROOT/'data/input_manifest.csv'
TEXT_DIR=ROOT/'private/clean_text'
TEXT_DIR.mkdir(parents=True,exist_ok=True)
WORD=re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)?")
# Explicit small thematic seed lists, not an independent ESG quality measure.
THEMES={
 'climate_energy':r'climate|carbon|emissions?|decarbonis[ae]\w*|renewables?|energy|greenhouse',
 'resources':r'water|waste|biodiversity|ecosystems?|recycling|pollution|environment(?:al)?',
 'workforce':r'employees?|workforce|workers?|health|safety|training|talent|wellbeing',
 'community_inclusion':r'communities|community|diversity|inclusion|equality|human rights|stakeholders?',
 'governance':r'governance|boards?|directors?|audit|ethics|compliance|remuneration',
 'risk_strategy':r'risks?|strateg(?:y|ic|ies)|opportunities|materiality|objectives?|targets?',
 'performance':r'performance|indicators?|metrics?|outcomes?|benchmark\w*|progress|kpis?',
 'value_creation':r'value creation|value preservation|value erosion|capitals?|business model'
}
LM={}; SYL={}
def init():
 with open(DICT,encoding='utf-8-sig',newline='') as f:
  for row in csv.DictReader(f):
   w=row['Word'].lower()
   SYL[w]=int(float(row['Syllables'] or 0))
   LM[w]=tuple(c for c in ('Negative','Positive','Uncertainty','Litigious','Constraining','Strong_Modal','Weak_Modal') if 0<int(float(row[c] or '0'))<=2024)
def fold_group(g):
 return 'anglo_american_family' if g in ('angloamerican','angloamericanplatinum','kumbaironore') else g
def norm_line(s):
 s=unicodedata.normalize('NFKC',s).strip()
 s=re.sub(r'\s+',' ',s)
 return s
def header_key(s):
 return re.sub(r'\d+','0',s.lower())
def syl_est(w):
 if SYL.get(w,0)>0:return SYL[w]
 a=len(re.findall(r'[aeiouy]+',w.lower()))
 if w.endswith('e') and a>1:a-=1
 return max(1,a)
def extract(row):
 p=PDFROOT/row['pdf_filename']
 pid=str(row['report_id'])
 try:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  if h.hexdigest()!=row['pdf_sha256']:raise ValueError('hash mismatch')
  with fitz.open(p) as d:
   pages=[page.get_text('text') for page in d]
  if len(pages)!=int(row['pdf_pages']):raise ValueError('page count mismatch')
  cover=' '.join(' '.join(pages[:4]).split())[:1800]
  ending=' '.join(' '.join(pages[-3:]).split())[-1200:]
  raw='\n'.join(pages)
  line_pages=[[norm_line(s) for s in page.splitlines() if s.strip()] for page in pages]
  # Remove short recurring navigation/header/footer lines only if present on >=25% of pages.
  freq=collections.Counter()
  for lines in line_pages:
   for line in set(header_key(x) for x in lines if len(x)<=100):
    freq[line]+=1
  repeat={k for k,v in freq.items() if v>=max(5,math.ceil(.25*len(pages)))}
  clean_lines=[]; repeated=0; excluded_awards=0
  award=re.compile(r'excellence in integrated reporting|\bEY\b.{0,90}\b(?:awards?|rank(?:ing|ed)?|adjudicat\w*|excellent|good)\b|\b(?:awards?|rank(?:ing|ed)?)\b.{0,90}\bEY\b|ernst\s*(?:&|and)\s*young.{0,90}\b(?:award|ranking)',re.I)
  for lines in line_pages:
   # If an award mention straddles neighbouring lines, remove that immediate context.
   flagged=set()
   for i in range(len(lines)):
    if award.search(' '.join(lines[i:i+2])):flagged.update(range(max(0,i-1),min(len(lines),i+3)))
   for i,s in enumerate(lines):
    if i in flagged:excluded_awards+=1;continue
    if header_key(s) in repeat or re.fullmatch(r'[\d\s\-–—/|.]+',s):repeated+=1;continue
    clean_lines.append(s)
  cleaned='\n'.join(clean_lines)
  cleaned=re.sub(r'(?<=[a-z])-\n(?=[a-z])','',cleaned)
  cleaned=re.sub(r'\s+',' ',cleaned).strip()
  tokens=[w.lower().replace('’',"'") for w in WORD.findall(cleaned)]
  n=len(tokens)
  if n<6000:raise ValueError('fewer than 6000 alphabetic words after cleaning')
  freq=collections.Counter(tokens)
  # Mean TTR with fixed 100-token non-overlapping blocks, comparable length.
  blocks=[tokens[i:i+100] for i in range(0,n-99,100)]
  mattr=sum(len(set(x))/100 for x in blocks)/len(blocks)
  sent=[WORD.findall(x) for x in re.split(r'[.!?]+\s+',cleaned)]; sent=[s for s in sent if 5<=len(s)<=150]
  sent_words=sum(len(s) for s in sent)
  avg_sent=sent_words/len(sent) if sent else 0
  syl=sum(syl_est(w)*c for w,c in freq.items())
  lm_counts=collections.Counter()
  for w,c in freq.items():
   for cat in LM.get(w,()):lm_counts[cat]+=c
  theme_counts={k:len(re.findall(r'\b(?:'+v+r')\b',cleaned.lower())) for k,v in THEMES.items()}
  total=sum(theme_counts.values()); theme_entropy=(-sum((v/total)*math.log(v/total) for v in theme_counts.values() if v)/math.log(len(THEMES))) if total else 0
  numerics=len(re.findall(r'(?<!\w)\d[\d,.%]*',cleaned))
  features={'clean_word_count':n,'log_word_count':math.log1p(n),'mean_word_length':sum(len(w)*c for w,c in freq.items())/n,'long_word_pct':100*sum(c for w,c in freq.items() if len(w)>=7)/n,'mattr100':mattr,'sentence_mean_words_approx':avg_sent,'flesch_approx':206.835-1.015*avg_sent-84.6*syl/n if sent else float('nan'),'sentence_coverage_pct':100*sent_words/n,'numeric_mentions_per_1000':1000*numerics/n,'theme_entropy':theme_entropy,'theme_breadth_per_1000':1000*total/n,'lm_dictionary_coverage_pct':100*sum(c for w,c in freq.items() if SYL.get(w,0)>0)/n,'removed_award_lines':excluded_awards,'removed_navigation_lines':repeated}
  for k,v in theme_counts.items():features['theme_'+k+'_per_1000']=1000*v/n
  for k in ('Negative','Positive','Uncertainty','Litigious','Constraining','Strong_Modal','Weak_Modal'):features['lm_'+k.lower()+'_per_1000']=1000*lm_counts[k]/n
  features['lm_net_tone_per_1000']=1000*(lm_counts['Positive']-lm_counts['Negative'])/n
  # Text file only used in private modelling; no labels in text pipeline.
  (TEXT_DIR/f'{pid}.txt').write_text(cleaned,encoding='utf-8')
  audit={'report_id':pid,'hash_verified':1,'pages_verified':1,'clean_word_count':n,'removed_award_lines':excluded_awards,'removed_navigation_lines':repeated,'cover_preview_private':cover,'ending_preview_private':ending,'status':'pass_extraction','reason':''}
  return dict(**row,split_group=fold_group(row['company_group_id']),**features),audit
 except Exception as e:
  return None,dict(report_id=pid,status='failed_extraction',reason=str(e))
def main():
 rows=list(csv.DictReader(MANIFEST.open(encoding='utf-8-sig')))
 features=[];audit=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1),initializer=init) as ex:
  for j,(feat,au) in enumerate(ex.map(extract,rows),1):
   if feat:features.append(feat)
   audit.append(au)
   if j%20==0:print(f'{j}/{len(rows)} checked; {len(features)} passed',flush=True)
 import pandas as pd
 pd.DataFrame(features).to_csv(ROOT/'data/extracted_features.csv',index=False)
 pd.DataFrame(audit).to_csv(ROOT/'private/extraction_audit_private.csv',index=False)
 pd.DataFrame(audit).drop(columns=['cover_preview_private','ending_preview_private'],errors='ignore').to_csv(ROOT/'data/extraction_audit.csv',index=False)
 print('Completed',len(features),len(audit),flush=True)
if __name__=='__main__':main()
