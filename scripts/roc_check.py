"""Separate ROC replication. Never replace the submitted Mac results."""
from B_strict import inputs,make_models,FoldPreprocessor,cv_splits,clone,T,ROOT,pd,np
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib.pyplot as plt
def run():
 X,y,f,t,_=inputs()
 models=make_models((y==0).sum()/y.sum(),True)
 a=pd.read_csv(T/'rerun_results.csv').query("technique=='Full'").nlargest(5,'ROC_AUC_mean')
 grid=np.linspace(0,1,1001)
 rows=[]
 for i,(tr,te) in cv_splits(f):
    for mode in ['ordinal_raw','onehot_scaled']:
        fp=FoldPreprocessor(t,encoding='onehot' if mode=='onehot_scaled' else 'ordinal',scale=mode!='ordinal_raw',min_frequency=10)
        A,B=fp.fit_transform_pair(X.iloc[tr],X.iloc[te])
        for m in a.algorithm:
            if models[m][1]!=mode: continue
            prob=clone(models[m][2]).fit(A,y.iloc[tr].to_numpy()).predict_proba(B)[:,1]
            auc=roc_auc_score(y.iloc[te],prob)
            x,u,_=roc_curve(y.iloc[te],prob)
            v=np.interp(grid,x,u);v[0]=0
            rows.append((m,i,auc,v))
            print(i,m,auc,flush=True)
 fig,ax=plt.subplots(figsize=(7.5,6.2))
 out=[]
 for m,ref in zip(a.algorithm,a.ROC_AUC_mean):
    vals=[r for r in rows if r[0]==m]
    mean=np.mean([r[2] for r in vals])
    out.append([m,ref,mean,mean-ref])
    ax.plot(grid,np.mean([r[3] for r in vals],axis=0),label=f'{m}   {mean:.4f}',lw=1.6)
 ax.plot([0,1],[0,1],'--',color='gray')
 ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Full-set ROC curves  /  Five-fold replication',xlim=(0,1),ylim=(0,1.02))
 ax.legend(loc='lower right',title='Mean AUC across folds')
 fig.tight_layout();fig.savefig(ROOT/'figures/B_ROC.png',dpi=160)
 pd.DataFrame(out,columns=['algorithm','Mac_AUC','replication_AUC','difference']).to_csv(T/'roc_check.csv',index=False)
if __name__=='__main__': run()
