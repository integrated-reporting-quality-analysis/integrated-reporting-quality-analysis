"""Exploratory diagnostic: is sector alone predictive? Not part of primary model selection."""
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score,roc_auc_score,balanced_accuracy_score,accuracy_score
ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'data/final_dataset.csv').merge(pd.read_csv(ROOT/'results/split_assignments.csv')[['report_id','partition','inner_validation_fold']],on='report_id',validate='one_to_one')
train=d[d.partition=='train'].reset_index(drop=True);test=d[d.partition=='test'].reset_index(drop=True)
cv=[(np.flatnonzero(train.inner_validation_fold.to_numpy()!=i),np.flatnonzero(train.inner_validation_fold.to_numpy()==i)) for i in sorted(train.inner_validation_fold.unique())]
p=Pipeline([('onehot',OneHotEncoder(handle_unknown='ignore')),('logistic',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42))])
g=GridSearchCV(p,{'logistic__C':[.1,1,10]},scoring='f1_macro',cv=cv,refit=True)
g.fit(train[['broad_sector']],train.quality_label)
prob=g.predict_proba(test[['broad_sector']])[:,1];pred=g.predict(test[['broad_sector']])
out=pd.DataFrame([dict(model='Sector-only logistic (exploratory diagnostic)',cv_macro_f1=g.best_score_,macro_f1=f1_score(test.quality_label,pred,average='macro'),roc_auc=roc_auc_score(test.quality_label,prob),balanced_accuracy=balanced_accuracy_score(test.quality_label,pred),accuracy=accuracy_score(test.quality_label,pred),best_C=g.best_params_['logistic__C'])])
out.to_csv(ROOT/'results/sector_only_diagnostic.csv',index=False);print(out.to_string(index=False))
