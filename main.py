import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay

FEATURES=['Age','MMSE','FunctionalAssessment','ADL','MemoryComplaints','FamilyHistoryAlzheimers','Diabetes','Hypertension','BMI']
def demo():
    r=np.random.default_rng(42); n=1000
    d=pd.DataFrame({'Age':r.integers(60,90,n),'MMSE':r.uniform(15,30,n),'FunctionalAssessment':r.uniform(0,10,n),'ADL':r.uniform(0,10,n),'MemoryComplaints':r.binomial(1,.35,n),'FamilyHistoryAlzheimers':r.binomial(1,.25,n),'Diabetes':r.binomial(1,.2,n),'Hypertension':r.binomial(1,.4,n),'BMI':r.normal(27,4,n)})
    z=-1+.035*(d.Age-75)-.22*(d.MMSE-24)-.15*(d.FunctionalAssessment-5)-.12*(d.ADL-5)+.8*d.MemoryComplaints+.4*d.FamilyHistoryAlzheimers
    d['Diagnosis']=r.binomial(1,1/(1+np.exp(-z))); return d

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv'); p.add_argument('--out',default='results'); p.add_argument('--skip-shap',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.csv) if a.csv else demo(); d=d.dropna(subset=['Diagnosis']).copy(); X=d[FEATURES].apply(pd.to_numeric,errors='raise'); y=d.Diagnosis.astype(int); assert set(y)=={0,1}
    if 'PatientID' in d and d.PatientID.duplicated().any(): raise ValueError('Repeated patients require a group-based split.')
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    models={'Logistic Regression':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000)), 'Random Forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=200,min_samples_leaf=5,random_state=42)), 'Gradient Boosting':make_pipeline(SimpleImputer(strategy='median'),GradientBoostingClassifier(random_state=42))}
    rows=[]; fig,ax=plt.subplots()
    for name,m in models.items():
        m.fit(Xtr,ytr); pred=m.predict(Xte); prob=m.predict_proba(Xte)[:,1]; rows.append([name,accuracy_score(yte,pred),precision_score(yte,pred,zero_division=0),recall_score(yte,pred),f1_score(yte,pred),roc_auc_score(yte,prob)]); RocCurveDisplay.from_predictions(yte,prob,name=name,ax=ax)
    fig.tight_layout(); fig.savefig(out/'roc.png',dpi=160); plt.close(fig)
    scores=pd.DataFrame(rows,columns=['Model','Accuracy','Precision','Recall','F1','ROC-AUC']); scores.to_csv(out/'metrics.csv',index=False); print(scores.to_string(index=False)); print('Mode:', 'external CSV' if a.csv else 'SYNTHETIC DEMO')
    m=models['Random Forest']; ConfusionMatrixDisplay.from_estimator(m,Xte,yte); plt.tight_layout(); plt.savefig(out/'confusion.png',dpi=160); plt.close()
    if not a.skip_shap:
        import shap
        xx=pd.DataFrame(m[0].transform(Xte),columns=FEATURES); values=shap.TreeExplainer(m[1]).shap_values(xx)
        v=values[1] if isinstance(values,list) else (values[:,:,1] if values.ndim==3 else values)
        shap.summary_plot(v,xx,show=False); plt.tight_layout(); plt.savefig(out/'shap.png',dpi=160,bbox_inches='tight'); plt.close()
    (out/'mode.txt').write_text('External CSV; provenance must be verified' if a.csv else 'Synthetic demonstration; not clinical evidence')
if __name__=='__main__': main()
