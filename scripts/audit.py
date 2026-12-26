from B_strict import pd,np,T,references,SVM
keys=['algorithm','technique','k']
metrics=['CA','F1','Precision','Recall','Specificity','NPV','GPS','ROC_AUC']
def audit():
 d=pd.read_csv(T/'rerun_folds.csv')
 s=pd.read_csv(T/'rerun_results.csv')
 a,b=references()
 ref=pd.concat([a.assign(technique='Full',k=132),b[b.technique!='Full']],ignore_index=True)
 assert len(d)==290 and len(s)==len(ref)==58
 assert not d.duplicated(keys+['fold']).any() and set(d.fold)==set(range(5))
 assert d.groupby(keys).size().eq(5).all() and d[metrics].apply(lambda c:c.between(0,1).all()).all()
 z=d.groupby(keys)[metrics].agg(['mean','std'])
 z.columns=['_'.join(c) for c in z.columns]
 raw=s.set_index(keys).sort_index()
 assert z.index.equals(raw.index) and z.index.equals(ref.set_index(keys).sort_index().index)
 np.testing.assert_allclose(z,raw[z.columns],rtol=0,atol=1e-12)
 f=pd.read_csv(T.parent/'data/processed/folds_strict.csv')
 n=pd.crosstab(f.fold,f.flourishing_all4)
 d['TN']=(d.fold.map(n[0])*d.Specificity).round().astype(int)
 d['TP']=(d.fold.map(n[1])*d.Recall).round().astype(int)
 d['FN']=d.fold.map(n[1])-d.TP
 d['FP']=d.fold.map(n[0])-d.TN
 tn,tp,fn,fp=[d[c] for c in ['TN','TP','FN','FP']]
 for m,r in [('CA',(tn+tp)/(tn+tp+fn+fp)),('F1',2*tp/(2*tp+fp+fn)),('Precision',tp/(tp+fp)),('Recall',tp/(tp+fn)),('Specificity',tn/(tn+fp)),('NPV',tn/(tn+fn)),('GPS',4/(1/d.Precision+1/d.Recall+1/d.Specificity+1/d.NPV))]:
    np.testing.assert_allclose(r,d[m],rtol=0,atol=1e-12)
 counts=d.groupby(keys)[['TN','FP','FN','TP']].sum()
 counts.to_csv(T/'confusion_counts.csv')
 cols=[m+'_mean' for m in metrics if m not in ('Specificity','NPV')]
 comp=s[keys+cols].merge(ref[keys+cols],on=keys,suffixes=('_Mac','_team'),validate='one_to_one')
 for m in cols:comp[m+'_delta']=comp[m+'_Mac']-comp[m+'_team']
 comp.to_csv(T/'comparison.csv',index=False)
 p=d[(d.algorithm==SVM)&((d.technique=='Full')|((d.technique=='LGBM')&(d.k==50)))].pivot(index='fold',columns='technique',values='CA')
 p['delta_pp']=100*(p.LGBM-p.Full)
 p.to_csv(T/'paired_SVM.csv')
 full=s[s.technique=='Full'].sort_values('CA_mean',ascending=False)
 full.to_csv(T/'Mac_full.csv',index=False)
 rq=s[s.algorithm.isin(b.algorithm)]
 rq.to_csv(T/'B_RQ1_strict_3models.csv',index=False)
 return full,rq,comp,p,counts
if __name__=='__main__':
 a,b,c,p,n=audit()
 print(c.filter(regex='_delta').abs().max(),p,n.loc[SVM].loc[[('Full',132),('LGBM',50)]])
 print(c.loc[c.CA_mean_delta.abs().idxmax(),keys+['CA_mean_delta']])
 print(b.query("technique=='LGBM' and k==25").iloc[:,[0,3]])
