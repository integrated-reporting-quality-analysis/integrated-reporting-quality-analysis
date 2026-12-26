"""Broad business-activity coding for descriptive coverage, not official JSE sectors."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
MAP={
'Financial services': 'absa alexanderforbes capitecbank coronationfundmanagers discovery investecgroup momentumgroup nedbank oldmutual outsurance psgkonsult santam standardbank'.split(),
'Mining, energy and resources':'africanrainbowminerals afrimat angloamerican angloamericanplatinum anglogoldashanti drdgold exxaroresources goldfields harmonygoldminingcompany impalaplatinum kumbaironore panafricanresources royalbafokengplatinum sasol thungelaresources'.split(),
'Consumer and retail':'bidcorporation clicks italtile mrprice oceana pepkor picknpaystores shoprite thefoschini thespar tigerbrands truworthsinternational woolworths'.split(),
'Healthcare and pharmaceuticals':'adcockingram aspenpharmacare lifehealthcare netcare'.split(),
'Real estate':'equitespropertyfund fortressreit growthpointproperties hypropinvestments irongate lighthouseproperties nepirockcastlenv resilientreit vukilepropertyfund'.split(),
'Industrials and logistics':'aeci barloworld imperiallogistics kapindustrial motus omnia reunert sappi super thebidvest wilsonbaylyholmesovcon'.split(),
'Technology, telecom and media':'datatec mtn multichoice naspers telkomsasoc vodacom'.split(),
'Diversified holdings and other services':'advtech africanrainbowcapitalinvestments hoskenconsolidatedinvestments remgro southernsun suninternational tsogosungaming'.split()
}
lookup={g:s for s,groups in MAP.items() for g in groups}
p=ROOT/'data/final_dataset.csv';d=pd.read_csv(p)
assert set(d.company_group_id)==set(lookup)
d['broad_sector']=d.company_group_id.map(lookup)
d.to_csv(p,index=False)
sources=d.sort_values('report_year',ascending=False).drop_duplicates('company_group_id')[['company_group_id','company','broad_sector','report_id','report_year','report_url']]
sources['coding_basis']='Broad business activity category; researcher judgement, not official exchange classification; for descriptive coverage only'
sources.to_csv(ROOT/'data/sector_coding.csv',index=False)
c=pd.crosstab(d.broad_sector,d.quality_label).rename(columns={0:'lower_ranked',1:'high_ranked'});c['total']=c.sum(axis=1);c['company_groups']=d.groupby('broad_sector').company_group_id.nunique()
c.to_csv(ROOT/'results/sector_coverage.csv')
print(c.to_string())
