from B_strict import ROOT, references, SVM, T
import matplotlib.pyplot as plt
import pandas as pd
figdir=ROOT/'figures'
def render():
    from audit import audit
    a,b,c,p,counts=audit()
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(7,5.7))
    ConfusionMatrixDisplay(counts.loc[(SVM,"Full",132)].to_numpy().reshape(2,2),display_labels=["0","1"]).plot(ax=ax,cmap="Blues",colorbar=False,values_format=",d",text_kw={"fontsize":18})
    ax.set_title("Full-set linear SVM  /  32,934 held-out predictions")
    fig.tight_layout();fig.savefig(figdir/"B_CM.png",dpi=180);plt.close(fig)
    b.to_csv(T/'B_RQ1_strict_3models.csv',index=False)
    plt.rcParams.update({'font.size':12,'text.color':'#183446','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
    fig,ax=plt.subplots(figsize=(10,5.6))
    z=b[b.algorithm==SVM]
    for m,color in zip(['MI','RF','L1-LR','LGBM'],['#8872A8','#397AA9','#C05B25','#008074']):
        q=z[z.technique==m].sort_values('k')
        ax.plot(range(4),100*q.CA_mean,'o-',label=m,color=color,lw=2.5)
    ax.axhline(a.iloc[0].CA_mean*100,color='#203648',ls='--',label='All 132')
    ax.set_xticks(range(4),['10','25','50','100'])
    ax.set(xlabel='Predictors selected per training fold',ylabel='Mean accuracy (%)')
    ax.grid(axis='y',alpha=.23);ax.legend(loc='lower right',ncol=2)
    ax.set_title('Calibrated linear SVM across four selection methods',pad=16)
    fig.tight_layout();fig.savefig(figdir/'B_RQ1.png',dpi=170);plt.close(fig)
    for file,names,vals,xlabel in [('B_accuracy',a.algorithm,a.CA_mean*100,'Mean accuracy (%)'),('B_SHAP',None,None,'Mean absolute SHAP value')]:
        if names is None:
            h=pd.read_csv(T/'part3_shap_top20_strict.csv').head(8)
            names=h.variable;vals=h.mean_abs_shap
        fig,ax=plt.subplots(figsize=(10,5.6))
        ax.barh(names,vals,color=['#008074']+['#40658A']*(len(vals)-1),height=.65)
        ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.15);ax.set_xlabel(xlabel)
        for i,v in enumerate(vals):ax.text(v+max(vals)*.012,i,format(v,'.2f' if file=='B_accuracy' else '.3f'),va='center')
        fig.tight_layout();fig.savefig(figdir/(file+'.png'),dpi=170);plt.close(fig)
if __name__=='__main__':render()
