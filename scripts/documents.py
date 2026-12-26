from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import pandas as pd
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from pptx import Presentation
from pptx.util import Inches as I,Pt as P
from pptx.dml.color import RGBColor as RGB
d=Document(); sec=d.sections[0]
sec.left_margin=sec.right_margin=Inches(.65);sec.top_margin=sec.bottom_margin=Inches(.6)
d.styles['Normal'].font.size=Pt(10.5)
sec.header.paragraphs[0].text='CENG 464     /     NSCH 2023                                           RQ1     •     CLASSIFICATION'
h=d.add_heading;p=d.add_paragraph
f=pd.read_csv('tables/Mac_full.csv')
b=pd.read_csv('tables/B_RQ1_strict_3models.csv')
z=b[b.algorithm.str.startswith('Linear SVM')]
h('Fewer predictors, similar accuracy',0)
p('On the NSCH 2023 strict dataset, a calibrated linear SVM reached 78.108% mean accuracy with 50 LightGBM-selected predictors and 78.096% with all 132 predictors. The smaller model used 62.1% fewer input variables. The gain of 0.012 percentage points represents four additional correct predictions across the five held-out folds.')
h('Study design',2)
p('Of 32,934 children, 18,990 met all four flourishing criteria and 13,944 did not. Always predicting the majority class would yield 57.66% accuracy. We used the same five stratified folds as the feature selection team. Each child contributed one held-out prediction per configuration. Imputation, encoding and scaling where applicable were fitted within training folds. The 132 predictors refer to original variables before encoding.')
p('We report the ten classifiers retained in the team benchmark. Accuracy (CA) determines the full-set ranking. F1, precision and recall refer to class 1. GPS is the harmonic mean of precision, recall, specificity and negative predictive value within each fold, with zero for any zero component. We report fold means and sample standard deviations.')
def table(df,head,values,sd=False):
 t=d.add_table(rows=0,cols=len(values)+1);t.style='Light Shading Accent 1';t.autofit=False
 for j,col in enumerate(t.columns):col.width=Inches(1.53 if j==0 else 5.53/len(values))
 for line in [head]+[[str(v.algorithm).replace(' (Calibrated)','').replace('Gaussian Naive Bayes','Gaussian NB') if sd else str(v.k)]+[f'{v[m+"_mean"]:.3f} ± {v[m+"_std"]:.3f}' if sd else f'{v[m+"_mean"]:.4f}' for m in values] for _,v in df.iterrows()]:
  for cell,txt in zip(t.add_row().cells,line):
   q=cell.paragraphs[0];q.paragraph_format.space_after=Pt(3);q.paragraph_format.space_before=Pt(3);q.add_run(txt).font.size=Pt(7.5 if sd else 9)
metrics=['CA','F1','Precision','Recall','GPS','ROC_AUC']
h('Full-set results across five folds',2)
table(f,['Classifier','CA','F1','Precision','Recall','GPS','AUC'],metrics,True)
p('Linear SVM led on accuracy (0.7810) and F1 (0.8198). Logistic regression had the highest mean ROC AUC (0.8542) and GPS (0.7701). The choice of metric matters because the SVM recovered more positive cases but had lower specificity than logistic regression (0.6672 vs 0.7294).')
d.add_page_break()
h('RQ1  /  How far can we reduce the inputs?',1)
p('Three classifiers appear in both the final ten-model benchmark and the team’s reduced-set sweep. We retained calibrated linear SVM, logistic regression and XGBoost for 48 reduced configurations. Each used 10, 25, 50 or 100 predictors ranked by mutual information, L1 logistic regression, random forest or LightGBM within each training fold.')
d.add_picture('figures/B_RQ1.png',width=Inches(6.2))
h('Linear SVM with LightGBM feature selection',2)
table(pd.concat([z[z.technique=='LGBM'],z[z.technique=='Full']]),['Predictors','CA','F1','Precision','Recall','GPS','AUC'],metrics)
p('The 25-variable model lost 0.34 percentage points of accuracy relative to the full set. With 50 variables, mean F1 matched the full-set value at four decimals. The number of selected variables was fixed, but their identities could change between folds. These comparisons are descriptive. Selecting a configuration on the same folds does not establish statistical equivalence or independent test performance.')
p('The 50-variable SVM made 18 fewer false-positive errors and 14 more false-negative errors. It had higher accuracy on one fold, lower accuracy on two and tied on two. Clustering requires a separate assessment.')
d.add_page_break()
h('Where the classifier makes mistakes',1)
p('Out-of-fold predictions for the full-set SVM yielded 16,416 true positives and 9,304 true negatives. The SVM classified 4,640 children as flourishing when they did not meet all four criteria and missed 2,574 positive cases.')
t=d.add_table(rows=1,cols=2)
for cell,file in zip(t.rows[0].cells,['B_ROC','B_CM']):cell.paragraphs[0].add_run().add_picture('figures/'+file+'.png',width=Inches(3.32))
p('Left, a separate five-fold rerun of the top five models by AUC. The original CSV files contain aggregate scores only. Right, counts recovered from class totals, recall and specificity in the original folds.')
h('What influenced the LightGBM model?',2)
d.add_picture('figures/B_SHAP.png',width=Inches(5.15))
p('The team calculated TreeSHAP on a sample of 3,000 children using a separate LightGBM model fitted to the full strict cohort. Grades ranked first, followed by an indicator of mental, emotional, developmental or behavioral problems and parent–child communication. These associations describe LightGBM predictions and do not establish causality.')
p('Source  /  B classification rerun, 290 fold results. Team inputs and SHAP estimates from Humalaya/Data_Mining_Project, project_full, 02f5311. Across 58 matched configurations, the largest accuracy gap was 0.189 percentage points for full-set random forest.')
d.save('report/B_Final.docx')
prs=Presentation();prs.slide_width=I(13.333);prs.slide_height=I(7.5)
def label(x,y,w,h,txt,sz=18,bold=False,col='15324A'):
 box=slide.shapes.add_textbox(I(x),I(y),I(w),I(h));tf=box.text_frame;tf.word_wrap=True
 run=tf.paragraphs[0].add_run();run.text=txt;fo=run.font;fo.name='Calibri';fo.size=P(sz);fo.bold=bold;fo.color.rgb=RGB.from_string(col)
for j,(title,img,big,body,note) in enumerate([
('Can fewer predictors preserve accuracy?','B_RQ1','132 → 50','With 62.1% fewer predictors, the calibrated linear SVM reached 78.11% mean accuracy.','32.934 çocuk için beş ortak fold kullandık. LightGBM her eğitim katında 50 değişken seçti. Sınıflandırmayı SVM yaptı. Doğruluk 132 değişkende %78,096 ve 50 değişkende %78,108. Dört ek doğru tahmin var. Üstünlük iddia etmiyoruz.'),
('Linear SVM leads on full-set accuracy','B_accuracy','78.10%','The majority baseline reached 57.66%. Logistic regression led on GPS at 0.7701.','Tam set burada strict verisinin 132 geçerli değişkeni. On modelin her biri aynı test katlarıyla değerlendirildi.'),
('The five leading ROC curves nearly overlap','B_ROC','0.8542','Logistic regression led on the original run. The curves show a separate five-fold replication.','CSV dosyaları bireysel olasılıkları içermediği için eğrileri aynı katlarda ayrı eğitimle elde ettik. ROC farklı eşiklerdeki doğru ve yanlış pozitif oranlarını karşılaştırır. AUC sıralama gücünü ölçer.'),
('Linear SVM identifies most positive cases','B_CM','86.45%','Mean recall across five folds. The model missed 2,574 positives and produced 4,640 false positives.','Satırlar gerçek sınıfları, sütunlar tahminleri gösteriyor. Her çocuk bir defa test edildi.'),
('School grades rank first in LightGBM','B_SHAP','3,000','Children sampled for the team’s TreeSHAP analysis. These associations describe the separate LightGBM model and do not establish causality.','Bu grafik ayrı bir LightGBM modelini açıklıyor. SVM için değişken önemi çıkaramayız. RQ1 için sonuç, 50 değişkenle benzer doğruluk gözlemlediğimizdir. İstatistiksel eşdeğerlik iddia etmiyoruz.')
],1):
 slide=prs.slides.add_slide(prs.slide_layouts[6])
 label(.5,.25,12,.4,'CENG 464    /    NSCH 2023 STRICT                                      RQ1    •    CLASSIFICATION',14,True,'00776E')
 label(.5,.8,12.45,.82,title,30,True)
 slide.shapes.add_picture('figures/'+img+'.png',I(1.45 if j in [3,4] else .5),I(1.72),width=I(5.48 if j in [3,4] else 7.9))
 label(8.65,2.02,4.3,.8,big,32,True,'00776E');label(8.65,3.03,4.15,3.4,body,19)
 label(.5,6.88,12.3,.48,'NSCH strict   /   Five folds     •     32,934 children                                         B    /    0'+str(j),13,False,'486077')
 slide.notes_slide.notes_text_frame.text=note
prs.save('slides/B_Final.pptx')
