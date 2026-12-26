"""Grouped predictive evaluation. No model is selected using held-out test metrics."""
from pathlib import Path
import sys, re, json, math, collections, warnings, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, brier_score_loss)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from sklearn.base import clone
import sklearn,xgboost
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
RANDOM=42
NORM=['mean_word_length','long_word_pct','mattr100','sentence_mean_words_approx','flesch_approx','numeric_mentions_per_1000','theme_entropy','theme_breadth_per_1000']+['theme_'+x+'_per_1000' for x in ('climate_energy','resources','workforce','community_inclusion','governance','risk_strategy','performance','value_creation')]+['lm_'+x+'_per_1000' for x in ('negative','positive','uncertainty','litigious','constraining','strong_modal','weak_modal')]
# Net-tone and dictionary coverage are reported descriptively, not duplicated in primary predictors.
LENGTH=['log_word_count']
def preproc(cols,scale=False):
 steps=[('impute',SimpleImputer(strategy='median'))]
 if scale:steps.append(('scale',StandardScaler()))
 return ColumnTransformer([('numeric',Pipeline(steps),cols)],remainder='drop')
def seqs(df):
 return df['split_group']
def prepare_text(df):
 # Exact corporate name variants removed from each firm's own narrative; other
 # proper nouns can remain. Entire companies/selected families are held out.
 names=[]
 for name in df.company.unique():
  root=re.sub(r'\b(?:limited|ltd|plc|holdings|group|company)\b','',name,flags=re.I)
  root=' '.join(root.split())
  if len(root)>=4:names.append(root)
 names=sorted(set(names),key=len,reverse=True)
 # Names from the selection frame, no outcome used.
 pattern=re.compile(r'\b(?:'+'|'.join(re.escape(n) for n in names)+r')\b',re.I)
 texts=[]
 for row in df.itertuples():
  raw=(ROOT/'private/clean_text'/f'{row.report_id}.txt').read_text(encoding='utf-8')
  raw=pattern.sub(' ',raw)
  raw=re.sub(r'\b\d+(?:[.,]\d+)*\b',' ',raw)
  texts.append(raw)
 return texts
def model_specs():
 lr=lambda:LogisticRegression(class_weight='balanced',max_iter=3000,random_state=RANDOM)
 tf=lambda:TfidfVectorizer(lowercase=True,strip_accents='unicode',stop_words='english',min_df=3,max_df=.90,max_features=3500,ngram_range=(1,2),sublinear_tf=True)
 rf=RandomForestClassifier(n_estimators=350,random_state=RANDOM,class_weight='balanced_subsample',n_jobs=1)
 xgb=XGBClassifier(n_estimators=200,random_state=RANDOM,n_jobs=1,eval_metric='logloss',tree_method='hist',subsample=.85,colsample_bytree=.85,reg_lambda=2)
 return {
 'Majority baseline':(DummyClassifier(strategy='most_frequent'),{}),
 'Length-only logistic':(Pipeline([('prep',preproc(LENGTH,True)),('model',lr())]),{'model__C':[.1,1,10]}),
 'Logistic (normalised)':(Pipeline([('prep',preproc(NORM,True)),('model',lr())]),{'model__C':[.01,.1,1,10]}),
 'Random forest (normalised)':(Pipeline([('prep',preproc(NORM)),('model',rf)]),{'model__max_depth':[3,6,None],'model__min_samples_leaf':[3,6]}),
 'XGBoost (normalised)':(Pipeline([('prep',preproc(NORM)),('model',xgb)]),{'model__max_depth':[2,3],'model__learning_rate':[.03,.08],'model__min_child_weight':[2,5]}),
 'TF-IDF logistic':(Pipeline([('prep',ColumnTransformer([('tfidf',tf(),'model_text')],remainder='drop')),('model',lr())]),{'model__C':[.1,1,10]}),
 'Hybrid logistic':(Pipeline([('prep',ColumnTransformer([('tfidf',tf(),'model_text'),('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NORM)],remainder='drop',sparse_threshold=1.0)),('model',lr())]),{'model__C':[.01,.1,1,10]})}
def metrics(y,p,prob):
 cm=confusion_matrix(y,p,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
 return {'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'f1_high':f1_score(y,p,zero_division=0),'precision_high':precision_score(y,p,zero_division=0),'recall_high':recall_score(y,p,zero_division=0),'specificity':tn/(tn+fp) if tn+fp else np.nan,'roc_auc':roc_auc_score(y,prob),'average_precision':average_precision_score(y,prob),'brier':brier_score_loss(y,prob),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
def subgroup_ci(y,p,prob,g,n=2000):
 # Cluster bootstrap preserves all observations inside a sampled held-out group.
 rng=np.random.default_rng(2026); unique=np.unique(g); ix={u:np.flatnonzero(g==u) for u in unique}; vals=[]
 for _ in range(n):
  i=np.concatenate([ix[u] for u in rng.choice(unique,len(unique),replace=True)])
  if len(np.unique(y[i]))<2:continue
  vals.append((f1_score(y[i],p[i],average='macro',zero_division=0),roc_auc_score(y[i],prob[i]),balanced_accuracy_score(y[i],p[i])))
 v=np.asarray(vals)
 return dict(bootstrap_valid=len(v),**{f'{k}_{q}':float(np.quantile(v[:,i],z)) for i,k in enumerate(['macro_f1','roc_auc','balanced_accuracy']) for q,z in [('ci_low',.025),('ci_high',.975)]})
def save_plots(df,metricsdf,pred,selected,coeff):
 plt.style.use('default')
 fig,ax=plt.subplots(figsize=(7,4))
 c=pd.crosstab(df.report_year,df.quality_label).reindex(columns=[0,1])
 c.columns=['Lower-ranked','High-ranked'];c.plot(kind='bar',ax=ax,color=['#d79739','#287c8e'])
 ax.set(xlabel='Report year',ylabel='Number of reports',title='Class distribution by report year');ax.tick_params(axis='x',rotation=0);ax.legend(frameon=False)
 for bar in ax.containers:ax.bar_label(bar,fontsize=9)
 fig.tight_layout();fig.savefig(OUT/'fig1_class_distribution.png',dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.7));q=metricsdf.set_index('model')[['macro_f1','roc_auc']].rename(columns={'macro_f1':'Macro-F1','roc_auc':'ROC-AUC'});q.plot(kind='barh',ax=ax,color=['#287c8e','#d79739'])
 ax.set(xlim=(0,1.05),xlabel='Held-out score',ylabel='',title='Held-out performance (company-group split)');ax.legend(frameon=False,loc='lower right');fig.tight_layout();fig.savefig(OUT/'fig2_model_comparison.png',dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(5.8,5));z=pred[pred.model==selected];cm=confusion_matrix(z.actual,z.predicted,labels=[0,1]);im=ax.imshow(cm,cmap='Blues')
 for i in range(2):
  for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=17,color='white' if cm[i,j]>cm.max()*.7 else 'black')
 ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Lower','High'],yticklabels=['Lower','High'],xlabel='Predicted rank',ylabel='Observed EY rank',title='Selected model – held-out confusion matrix');fig.tight_layout();fig.savefig(OUT/'fig3_confusion_matrix.png',dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(6.5,5))
 for name in metricsdf.model:
  if name=='Majority baseline':continue
  z=pred[pred.model==name];fpr,tpr,_=roc_curve(z.actual,z.prob_high);auc=roc_auc_score(z.actual,z.prob_high);ax.plot(fpr,tpr,label=f'{name} ({auc:.2f})',linewidth=1.5)
 ax.plot([0,1],[0,1],'--',color='grey');ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves on the held-out reports');ax.legend(fontsize=7,loc='lower right',frameon=False);fig.tight_layout();fig.savefig(OUT/'fig4_roc.png',dpi=220);plt.close(fig)
 if len(coeff):
  z=coeff.assign(abs=coeff.coefficient.abs()).nlargest(12,'abs').sort_values('coefficient')
  fig,ax=plt.subplots(figsize=(7,5));ax.barh(z.feature,z.coefficient,color=['#d79739' if v<0 else '#287c8e' for v in z.coefficient])
  ax.axvline(0,color='black',linewidth=.8);ax.set(xlabel='Standardised logistic coefficient',title='Normalised logistic model: strongest associations');fig.tight_layout();fig.savefig(OUT/'fig5_logistic_coefficients.png',dpi=220);plt.close(fig)
def run():
 df=pd.read_csv(DATA/'final_dataset.csv').sort_values('report_id').reset_index(drop=True)
 assert not df.duplicated(['company_group_id','report_year']).any()
 assert df.pdf_sha256.is_unique
 assert set(df.quality_label)=={0,1}
 df['model_text']=prepare_text(df)
 y=df.quality_label.to_numpy(int);g=df.split_group.to_numpy()
 outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=RANDOM)
 train,test=next(outer.split(df,y,g))  # fixed first fold, no outcome-based choice of held-out fold
 assert not set(g[train])&set(g[test])
 Xtr=df.iloc[train];Xte=df.iloc[test];ytr=y[train];yte=y[test];gtr=g[train];gte=g[test]
 cv=list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=RANDOM+1).split(Xtr,ytr,gtr))
 for a,b in cv:assert not set(gtr[a])&set(gtr[b]) and len(set(ytr[a]))==2 and len(set(ytr[b]))==2
 assign=df[['report_id','company','company_group_id','split_group','report_year','quality_label']].copy();assign['partition']='train';assign.loc[test,'partition']='test';assign['inner_validation_fold']=''; 
 for k,(_,b) in enumerate(cv):assign.loc[train[b],'inner_validation_fold']=str(k)
 assign.to_csv(OUT/'split_assignments.csv',index=False)
 # Avoid raw text/IDs/categories in numeric estimators. ColumnTransformer explicitly selects only feature columns.
 results=[];pframes=[];cvframes=[];models={};cis=[]
 for name,(est,grid) in model_specs().items():
  if name=='Majority baseline':
   # prior constant from training only; dummy most-frequent yields constant probabilities 0/1.
   est.fit(np.zeros((len(train),1)),ytr)
   p=est.predict(np.zeros((len(test),1)));prob=np.full(len(test),ytr.mean());bestcv=np.nan;params={}
  else:
   if isinstance(est,Pipeline):est.memory=str(ROOT/'private/model_cache')
   gs=GridSearchCV(est,grid,scoring={'macro_f1':'f1_macro','roc_auc':'roc_auc'},refit='macro_f1',cv=cv,n_jobs=3,error_score='raise',return_train_score=False)
   gs.fit(Xtr,ytr)
   est=gs.best_estimator_;p=est.predict(Xte);prob=est.predict_proba(Xte)[:,1];bestcv=gs.best_score_;params=gs.best_params_
   cr=pd.DataFrame(gs.cv_results_)[['params','mean_test_macro_f1','std_test_macro_f1','mean_test_roc_auc','std_test_roc_auc','rank_test_macro_f1']].copy();cr.insert(0,'model',name);cvframes.append(cr)
   models[name]=est
  rr={'model':name,'cv_macro_f1':bestcv,'best_parameters':json.dumps(params),**metrics(yte,p,prob)}
  results.append(rr);cis.append({'model':name,**subgroup_ci(yte,p,prob,gte)})
  pframes.append(pd.DataFrame({'model':name,'report_id':Xte.report_id.to_numpy(),'company_group_id':Xte.company_group_id.to_numpy(),'split_group':gte,'actual':yte,'predicted':p,'prob_high':prob}))
  print(name,'CV',round(bestcv,4) if np.isfinite(bestcv) else 'n/a','TEST F1',round(rr['macro_f1'],4),'AUC',round(rr['roc_auc'],4),flush=True)
 md=pd.DataFrame(results);pred=pd.concat(pframes,ignore_index=True)
 selected=md[md.model!='Majority baseline'].sort_values('cv_macro_f1',ascending=False,kind='stable').iloc[0]['model']
 md['chosen_by_training_cv']=md.model.eq(selected)
 md.to_csv(OUT/'model_metrics.csv',index=False);pred.to_csv(OUT/'test_predictions.csv',index=False);pd.concat(cvframes,ignore_index=True).to_csv(OUT/'training_cv_grid.csv',index=False);pd.DataFrame(cis).to_csv(OUT/'group_bootstrap_intervals.csv',index=False)
 # Additional diagnostic associations from the normalised logistic model, not causal effects.
 mod=models['Logistic (normalised)'];coef=pd.DataFrame({'feature':NORM,'coefficient':mod.named_steps['model'].coef_.ravel()});coef.to_csv(OUT/'logistic_coefficients.csv',index=False)
 # Held-out permutation importance diagnostic for numerical LR; no feature selection based on it.
 perm=permutation_importance(mod,Xte[NORM],yte,scoring='f1_macro',n_repeats=25,random_state=RANDOM,n_jobs=1)
 pd.DataFrame({'feature':NORM,'mean_drop_macro_f1':perm.importances_mean,'sd_drop':perm.importances_std}).sort_values('mean_drop_macro_f1',ascending=False).to_csv(OUT/'heldout_permutation_importance.csv',index=False)
 desc=df.groupby('quality_label')[NORM+LENGTH].agg(['mean','std','median']);desc.to_csv(OUT/'descriptive_by_label.csv')
 selected_row=md.loc[md.model.eq(selected)].iloc[0]
 summary={'records':len(df),'company_groups':df.company_group_id.nunique(),'split_groups':df.split_group.nunique(),'train_records':len(train),'test_records':len(test),'train_groups':len(set(gtr)),'test_groups':len(set(gte)),'train_label_counts':{str(k):int(v) for k,v in collections.Counter(ytr).items()},'test_label_counts':{str(k):int(v) for k,v in collections.Counter(yte).items()},'selected_model':selected,'selection_metric':'4-fold grouped CV macro-F1','selected_test_macro_f1':float(selected_row.macro_f1),'selected_test_roc_auc':float(selected_row.roc_auc),'selected_test_accuracy':float(selected_row.accuracy),'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__}}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
 save_plots(df,md,pred,selected,coef)
 print(json.dumps(summary,indent=2),flush=True)
 return summary
if __name__=='__main__':run()
