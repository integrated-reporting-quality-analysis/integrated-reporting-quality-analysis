"""Freeze the sample after extraction QA. Run before fitting models."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
r=ROOT
d=pd.read_csv(r/'data/extracted_features.csv')
# Criterion specified at QA before fitting: review anomalously low LM dictionary coverage;
# visual extraction review established pervasive garbled font encoding in three reports.
bad=d[d.lm_dictionary_coverage_pct<80].copy()
expected={59,159,389}
assert set(bad.report_id)==expected,'Extraction flags changed; review before training'
bad[['report_id','company','report_year','lm_dictionary_coverage_pct','sentence_coverage_pct']].assign(reason='PDF text contains pervasive font-encoding corruption; no OCR imputation attempted').to_csv(r/'data/excluded_after_extraction.csv',index=False)
m=d[d.lm_dictionary_coverage_pct>=80].copy().sort_values('report_id')
m['analysis_status']='retained_for_provisional_analysis'
assert len(m)==204 and m.pdf_sha256.is_unique
m.to_csv(r/'data/final_dataset.csv',index=False)
aud=pd.read_csv(r/'data/base_collection_audit.csv')
aud['final_analysis_status']='not_in_analysis'
aud.loc[aud.report_id.isin(m.report_id),'final_analysis_status']='retained_for_provisional_analysis'
aud.loc[aud.report_id.isin(bad.report_id),'final_analysis_status']='excluded_text_encoding_corruption'
aud.to_csv(r/'data/collection_and_analysis_audit.csv',index=False)
coverage=aud.groupby(['report_year','quality_label']).agg(ranking_rows=('report_id','size'),retained=('final_analysis_status',lambda x:(x=='retained_for_provisional_analysis').sum())).reset_index()
coverage['retained_pct']=100*coverage.retained/coverage.ranking_rows
coverage.to_csv(r/'results/availability_by_year_label.csv',index=False)
print('Analysis rows:',len(m),'company groups:',m.company_group_id.nunique(),'split groups:',m.split_group.nunique())
