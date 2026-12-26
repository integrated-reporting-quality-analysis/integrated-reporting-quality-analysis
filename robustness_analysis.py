"""Post-hoc robustness check on derived features only (no source report text).
Requires the authorised local data/final_dataset.csv. Public results are aggregate.
Primary held-out comparison is unchanged; this does not create a fresh test set.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, balanced_accuracy_score
import sklearn
FEATURES=['mean_word_length','long_word_pct','mattr100','sentence_mean_words_approx','flesch_approx','numeric_mentions_per_1000','theme_entropy','theme_breadth_per_1000']+['theme_'+x+'_per_1000' for x in ('climate_energy','resources','workforce','community_inclusion','governance','risk_strategy','performance','value_creation')]+['lm_'+x+'_per_1000' for x in ('negative','positive','uncertainty','litigious','constraining','strong_modal','weak_modal')]
SEEDS=(101,202,303,404,505)
MODELS=('Sector-only logistic','Numeric text-only logistic','Sector + numeric text logistic')
C_GRID=(.01,.1,1.,10.)
def pipeline(name, seed):
    components=[]
    if name!=MODELS[0]:
        components.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),FEATURES))
    if name!=MODELS[1]:
        components.append(('sector',OneHotEncoder(handle_unknown='ignore'),['broad_sector']))
    return Pipeline([('prep',ColumnTransformer(components)),('model',LogisticRegression(class_weight='balanced',max_iter=3000,random_state=seed))])
def evaluate(y,p,prob):
    return dict(macro_f1=f1_score(y,p,average='macro',zero_division=0),roc_auc=roc_auc_score(y,prob),accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p))
def run(root):
    d=pd.read_csv(root/'data/final_dataset.csv').sort_values('report_id').reset_index(drop=True)
    o=root/'results';o.mkdir(exist_ok=True)
    assert d.shape[0]==204 and d.split_group.nunique()==76
    assert not d[FEATURES+['broad_sector','quality_label','split_group','report_year']].isna().any().any()
    assert not d.duplicated(['company_group_id','report_year']).any()
    y=d.quality_label.values.astype(int);g=d.split_group.values
    predictions=[]; folds=[]; repeat_results=[]
    for seed in SEEDS:
        outer=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,y,g))
        for fold,(a,b) in enumerate(outer):
            assert set(g[a]).isdisjoint(g[b]) and len(np.unique(y[b]))==2
            train=d.iloc[a];test=d.iloc[b];ya=y[a];ga=g[a]
            inner=list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed+1000+fold).split(train,ya,ga))
            for t,v in inner:
                assert set(ga[t]).isdisjoint(ga[v]) and len(np.unique(ya[t]))==2 and len(np.unique(ya[v]))==2
            for name in MODELS:
                grid=GridSearchCV(pipeline(name,seed),{'model__C':list(C_GRID)},cv=inner,scoring='f1_macro',refit=True,n_jobs=1,error_score='raise')
                grid.fit(train,ya)
                prob=grid.predict_proba(test)[:,1];pred=grid.predict(test)
                folds.append(dict(seed=seed,fold=fold,model=name,train_reports=len(a),test_reports=len(b),train_groups=len(set(g[a])),test_groups=len(set(g[b])),group_overlap=0,best_C=grid.best_params_['model__C'],inner_cv_macro_f1=grid.best_score_,**evaluate(y[b],pred,prob)))
                predictions.extend(dict(seed=seed,fold=fold,model=name,report_id=int(d.iloc[i].report_id),split_group=g[i],actual=int(y[i]),predicted=int(p),prob_high=float(q)) for i,p,q in zip(b,pred,prob))
        print('Completed outer seed',seed,flush=True)
    pred=pd.DataFrame(predictions);fd=pd.DataFrame(folds)
    for (seed,name),p in pred.groupby(['seed','model'],sort=False):
        assert p.report_id.nunique()==len(p)==len(d)
        repeat_results.append(dict(seed=seed,model=name,**evaluate(p.actual,p.predicted,p.prob_high)))
    repeats=pd.DataFrame(repeat_results)
    agg=[]
    for name in MODELS:
        sub=repeats[repeats.model==name]
        r={'model':name,'repeats':len(sub)}
        for metric in ['macro_f1','roc_auc','accuracy','balanced_accuracy']:
            r.update({metric+'_mean':sub[metric].mean(),metric+'_sd':sub[metric].std(ddof=1),metric+'_min':sub[metric].min(),metric+'_max':sub[metric].max()})
        agg.append(r)
    agg=pd.DataFrame(agg)
    paired=[]
    for metric in ['macro_f1','roc_auc','accuracy','balanced_accuracy']:
        piv=repeats.pivot(index='seed',columns='model',values=metric)
        for name in (MODELS[1],MODELS[2]):
            dif=piv[name]-piv[MODELS[0]]
            paired.append(dict(comparison=name+' minus sector-only',metric=metric,mean_difference=dif.mean(),sd_across_repeats=dif.std(ddof=1),min_difference=dif.min(),max_difference=dif.max(),positive_repeats=int((dif>0).sum()),total_repeats=len(dif)))
    # Outcome-independent resampling index, paired group bootstrap of saved cross-fitted
    # predictions: conditional uncertainty only; no refits or independence of repetitions assumed.
    order=d.report_id.to_numpy(); arrays={}
    for name in MODELS:
        arrays[name]=np.stack([pred[(pred.seed==seed)&(pred.model==name)].set_index('report_id').loc[order][['predicted','prob_high']].to_numpy() for seed in SEEDS])
    ix=[np.flatnonzero(g==v) for v in np.unique(g)];rng=np.random.default_rng(624)
    diffs=[]
    # Fit adjusted feature contrasts: per-feature OLS, with sector/year indicator controls.
    # Design ranks can vary in bootstrap samples; residualised label remains identifiable.
    X0=np.column_stack((np.ones(len(d)),pd.get_dummies(d.broad_sector,drop_first=True,dtype=float).to_numpy(),pd.get_dummies(d.report_year,drop_first=True,dtype=float).to_numpy()))
    F=d[FEATURES].to_numpy(float)
    def adjusted(i):
        w=X0[i];a=y[i].astype(float);v=F[i];res=a-w@np.linalg.lstsq(w,a,rcond=None)[0]
        den=res@res
        return res@v/den if den>1e-10 else None
    base=adjusted(np.arange(len(d)));adjusted_replicates=[]
    for _ in range(2000):
        i=np.concatenate([ix[k] for k in rng.integers(len(ix),size=len(ix))])
        if len(np.unique(y[i]))<2:continue
        val=adjusted(i)
        if val is not None:adjusted_replicates.append(val)
        # Fast binary F1, AUC via scipy rankdata; evaluate each repetition with same group draw.
        from scipy.stats import rankdata
        scores={}
        for name,a in arrays.items():
            yp=a[:,i,0].astype(int);pr=a[:,i,1]
            yy=y[i]; pos=yy==1; neg=~pos
            tp=(yp[:,pos]==1).sum(axis=1);fn=pos.sum()-tp;tn=(yp[:,neg]==0).sum(axis=1);fp=neg.sum()-tn
            mf=.5*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))
            ranks=rankdata(pr,axis=1);auc=(ranks[:,pos].sum(axis=1)-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum())
            scores[name]=[mf.mean(),auc.mean()]
        diffs.append([scores[MODELS[1]][0]-scores[MODELS[0]][0],scores[MODELS[1]][1]-scores[MODELS[0]][1],scores[MODELS[2]][0]-scores[MODELS[0]][0],scores[MODELS[2]][1]-scores[MODELS[0]][1]])
    ci=np.quantile(np.array(diffs),[.025,.975],axis=0)
    cirows=[]
    for j,name in enumerate((MODELS[1],MODELS[2])):
        for k,metric in enumerate(('macro_f1','roc_auc')):
            cirows.append(dict(comparison=name+' minus sector-only',metric=metric,ci_low=ci[0,2*j+k],ci_high=ci[1,2*j+k],valid_bootstrap_replicates=len(diffs),method='conditional paired group bootstrap of saved OOF predictions; no refitting'))
    ci_f=np.quantile(np.asarray(adjusted_replicates),[.025,.975],axis=0)
    unadj=F[y==1].mean(0)-F[y==0].mean(0)
    adj=pd.DataFrame(dict(feature=FEATURES,unadjusted_difference=unadj,sector_year_adjusted_difference=base,cluster_bootstrap_ci_low=ci_f[0],cluster_bootstrap_ci_high=ci_f[1],valid_bootstrap_replicates=len(adjusted_replicates)))
    pred.to_csv(o/'robustness_oof_predictions_PRIVATE.csv',index=False)
    fd.to_csv(o/'robustness_fold_metrics.csv',index=False)
    repeats.to_csv(o/'robustness_repeat_metrics.csv',index=False)
    agg.to_csv(o/'robustness_model_summary.csv',index=False)
    pd.DataFrame(paired).to_csv(o/'robustness_paired_differences.csv',index=False)
    pd.DataFrame(cirows).to_csv(o/'robustness_paired_bootstrap.csv',index=False)
    adj.to_csv(o/'robustness_adjusted_features.csv',index=False)
    metadata=dict(status='post-hoc exploratory follow-up; not new independent holdout',records=len(d),groups=d.split_group.nunique(),features=len(FEATURES),outer_seeds=list(SEEDS),outer_folds=5,inner_folds=4,C_grid=list(C_GRID),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,bootstrap_repeats=len(diffs),raw_TFIDF_refit=False)
    (o/'robustness_metadata.json').write_text(json.dumps(metadata,indent=2))
    print(agg.to_string(index=False));print(pd.DataFrame(cirows).to_string(index=False));print(adj.to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();run(args.root.resolve())
