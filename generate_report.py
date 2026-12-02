"""
Builds project_report.pdf from the files that the notebook saves in results/.

Usage (from the repository root, after running the whole notebook):
    python generate_report.py --colab-link "https://colab.research.google.com/..." \
                              --github-link "https://github.com/<user>/ML-Capstone-Project" \
                              --name "Your Name"
"""
import argparse
import datetime
import json
import os
import sys

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, PageBreak, KeepTogether)

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'results')
OUT = os.path.join(BASE, 'project_report.pdf')

# ----------------------------------------------------------------- arguments
ap = argparse.ArgumentParser()
ap.add_argument('--colab-link', default='')
ap.add_argument('--github-link', default='')
ap.add_argument('--name', default='')
args = ap.parse_args()

if not args.colab_link:
    print('WARNING: no --colab-link given. The manual requires the Colab link inside the PDF.')
    args.colab_link = 'PASTE-YOUR-COLAB-LINK-HERE'

# ----------------------------------------------------------------- load data
def need(fname):
    path = os.path.join(RES, fname)
    if not os.path.exists(path):
        sys.exit(f'Missing {path}. Run the whole notebook first (Runtime > Run all) and copy results/ here.')
    return path


facts = json.load(open(need('facts.json')))
reg = pd.read_csv(need('regression_results.csv'), index_col=0)
clf = pd.read_csv(need('classification_results.csv'), index_col=[0, 1])
clu = pd.read_csv(need('clustering_results.csv')).set_index('Dataset')
prof_app = pd.read_csv(need('cluster_profiles_appliances.csv'), index_col=0)
prof_bike = pd.read_csv(need('cluster_profiles_bike.csv'), index_col=0)
tm_app = pd.read_csv(need('cluster_target_means_appliances.csv'), index_col=0)
tm_bike = pd.read_csv(need('cluster_target_means_bike.csv'), index_col=0)

# ----------------------------------------------------------------- styles
ss = getSampleStyleSheet()
BODY = ParagraphStyle('Body', parent=ss['Normal'], fontSize=10, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle('H1', keepWithNext=1, parent=ss['Heading1'], fontSize=16, spaceBefore=14, spaceAfter=8, textColor=colors.HexColor('#1F3A5F'))
H2 = ParagraphStyle('H2', keepWithNext=1, parent=ss['Heading2'], fontSize=12.5, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor('#2F5D8C'))
H3 = ParagraphStyle('H3', keepWithNext=1, parent=ss['Heading3'], fontSize=10.5, spaceBefore=6, spaceAfter=3)
CAP = ParagraphStyle('Cap', parent=ss['Normal'], fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor('#555555'), spaceAfter=8)
BUL = ParagraphStyle('Bul', parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=3, alignment=0)
TITLE = ParagraphStyle('Title2', parent=ss['Title'], fontSize=26, leading=32, textColor=colors.HexColor('#1F3A5F'))
SUB = ParagraphStyle('Sub', parent=ss['Normal'], fontSize=13, leading=18, alignment=TA_CENTER, textColor=colors.HexColor('#444444'))
CELL = ParagraphStyle('Cell', parent=ss['Normal'], fontSize=8.5, leading=10.5)

story = []
P = lambda t, st=BODY: story.append(Paragraph(t, st))
SP = lambda h=6: story.append(Spacer(1, h))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, BUL, bulletText='\u2022'))


def figure(fname, caption, width_cm=15.5):
    path = os.path.join(RES, fname)
    if not os.path.exists(path):
        P(f'<i>(figure {fname} not found)</i>', CAP)
        return
    w, h = ImageReader(path).getSize()
    width = width_cm * cm
    story.append(KeepTogether([Image(path, width=width, height=width * h / w), Paragraph(caption, CAP)]))


def table(df, col_widths=None, index=True, fmt=None, font=8.5):
    d = df.copy()
    header = ([d.index.name or ''] if index else []) + [str(c) for c in d.columns]
    rows = [[Paragraph(f'<b>{h}</b>', CELL) for h in header]]
    for idx, r in d.iterrows():
        cells = [Paragraph(str(idx), CELL)] if index else []
        for c in d.columns:
            v = r[c]
            if fmt and c in fmt:
                v = fmt[c](v)
            elif isinstance(v, float):
                v = f'{v:,.3f}'
            cells.append(Paragraph(str(v), CELL))
        rows.append(cells)
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#DCE6F2')),
        ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#999999')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F6F8FB')]),
        ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(t)
    SP(8)


def fit_level(r2):
    if r2 < 0.30:
        return 'weak'
    if r2 < 0.60:
        return 'moderate'
    return 'strong'


def sil_level(s):
    if s > 0.5:
        return 'strong'
    if s > 0.25:
        return 'reasonable'
    return 'weak'


def corr_sentence(d):
    return ', '.join(f'<font face="Courier">{k}</font> ({v:+.2f})' for k, v in d.items())


app_n, app_cols = facts['appliances_shape_raw']
bike_n, bike_cols = facts['bike_shape_raw']
today = datetime.date.today().strftime('%d %B %Y')

# ================================================================= COVER
SP(90)
P('Machine Learning Capstone Project', TITLE)
SP(6)
P('Regression, Classification and Clustering on the<br/>Appliances Energy and Bike Sharing Datasets', SUB)
SP(40)
if args.name:
    P(f'<b>{args.name}</b>', SUB)
P(today, SUB)
SP(30)
P('<b>Google Colab notebook:</b>', SUB)
P(f'<link href="{args.colab_link}" color="blue">{args.colab_link}</link>', ParagraphStyle('lk', parent=SUB, fontSize=10))
if args.github_link:
    SP(10)
    P('<b>GitHub repository:</b>', SUB)
    P(f'<link href="{args.github_link}" color="blue">{args.github_link}</link>', ParagraphStyle('lk2', parent=SUB, fontSize=10))
story.append(PageBreak())

# ================================================================= I. INTRODUCTION
P('I. Introduction', H1)
P('Project goal', H2)
P('The goal of this project is to apply the full machine learning pipeline (data acquisition, cleaning, exploratory analysis, '
  'modelling, evaluation and reporting) to two real-world datasets, using one algorithm from each of the three main task types:')
bullets([
    '<b>Regression</b> (Linear Regression): predict the energy used by household appliances (Wh) and the number of bike rentals per hour.',
    '<b>Classification</b> (Logistic Regression, compared with a Decision Tree): predict whether a time period has high or low consumption / demand.',
    '<b>Clustering</b> (K-Means): discover natural groups of time periods with similar weather and usage conditions, without using any label.',
])
P('Data description', H2)
P(f'<b>1. Appliances Energy Prediction</b> (UCI Machine Learning Repository). Readings every 10 minutes from a low-energy house, '
  f'with <b>{app_n:,} rows and {app_cols} columns</b>: indoor temperature and humidity sensors for nine rooms (<font face="Courier">T1-T9</font>, '
  f'<font face="Courier">RH_1-RH_9</font>), outdoor weather (temperature, pressure, humidity, wind speed, visibility, dew point), the '
  f'energy of lights, and the target <font face="Courier">Appliances</font> (energy use in Wh).')
P(f'<b>2. Bike Sharing Dataset, hourly version</b> (UCI Machine Learning Repository). Hourly bike rentals of a bike-sharing system in '
  f'Washington D.C. in 2011-2012, with <b>{bike_n:,} rows and {bike_cols} columns</b>: season, year, month, hour, holiday, weekday, '
  f'working day, weather situation, temperature, feels-like temperature, humidity, wind speed, and the target <font face="Courier">cnt</font> '
  f'(total rentals per hour).')
P(f'After preprocessing, <b>{facts["appliances_n_features"]} features</b> are used for Appliances and '
  f'<b>{facts["bike_n_features_encoded"]} features</b> (after One-Hot Encoding) for Bike Sharing.')
P(f'The complete code is in the Google Colab notebook: <link href="{args.colab_link}" color="blue">{args.colab_link}</link>')

# ================================================================= II. PREPROCESSING & EDA
P('II. Data Preprocessing and EDA', H1)
P('Summary of the cleaning steps', H2)
bullets([
    f'<b>Missing values and duplicates:</b> {facts["missing_total"]} missing values and {facts["duplicates_total"]} duplicated rows were found in total, '
    + ('so no imputation or row removal was needed.' if facts['missing_total'] == 0 and facts['duplicates_total'] == 0
       else 'and they were handled in the notebook.'),
    '<b>Removed columns:</b> <font face="Courier">rv1</font> and <font face="Courier">rv2</font> in Appliances (random variables with no information); '
    '<font face="Courier">instant</font> and <font face="Courier">dteday</font> in Bike Sharing (row index and date). '
    '<font face="Courier">casual</font> and <font face="Courier">registered</font> were removed because their sum equals the target '
    '<font face="Courier">cnt</font>, which would leak the answer.',
    '<b>Date features:</b> from the Appliances timestamp we extracted <font face="Courier">hour</font>, <font face="Courier">dayofweek</font> and <font face="Courier">month</font>.',
    '<b>Encoding:</b> in Bike Sharing, <font face="Courier">season</font>, <font face="Courier">weathersit</font>, <font face="Courier">mnth</font> and '
    '<font face="Courier">weekday</font> are nominal categories stored as numbers, so they were One-Hot Encoded (<font face="Courier">drop_first=True</font>). '
    'Appliances has no categorical features.',
    '<b>Splitting and scaling:</b> 80% training / 20% test (<font face="Courier">random_state=42</font>). <font face="Courier">StandardScaler</font> was fitted on the training set only '
    'and then applied to the test set to avoid data leakage.',
    f'<b>Outliers:</b> detected with box plots and the IQR rule. The target itself has {facts["target_outliers_pct_appliances"]:.1f}% outliers in Appliances and '
    f'{facts["target_outliers_pct_bike"]:.1f}% in Bike Sharing. We decided to <b>keep them</b>, because they are real events (heavy appliance use, rush hours), not measurement errors, '
    'and removing them would hide exactly the cases the model should learn.',
])

P('Key findings from the EDA', H2)
P(f'<b>Target distribution.</b> Both targets are right-skewed (skewness {facts["skew_appliances"]:.2f} for Appliances and {facts["skew_bike"]:.2f} for Bike Sharing): '
  'most periods have low values and a few have very high peaks. This is important because Linear Regression is sensitive to such extreme values.')
figure('eda_target_distributions.png', 'Figure 1. Distribution of the two target variables.')
P(f'<b>Correlations.</b> Features most correlated with the Appliances target: {corr_sentence(facts["top_corr_appliances"])}. '
  f'Features most correlated with the Bike Sharing target: {corr_sentence(facts["top_corr_bike"])}.')
P('In Appliances the individual correlations with the target are weak and the temperature sensors are strongly correlated with each other (multicollinearity). '
  'In Bike Sharing, the hour of the day and the temperature are the most related to demand, and <font face="Courier">temp</font> and <font face="Courier">atemp</font> are almost identical.')
figure('eda_corr_appliances.png', 'Figure 2. Correlation heatmap - Appliances.', 13.5)
figure('eda_corr_bike.png', 'Figure 3. Correlation heatmap - Bike Sharing.', 12.5)

# ================================================================= III. MODELING
P('III. Modeling and Results', H1)

# ---- Regression
P('1. Regression results (Linear Regression)', H2)
reg_tab = reg.copy()
reg_tab.index.name = 'Dataset'
reg_tab = reg_tab.rename(columns={'R2': 'R2 score'})
table(reg_tab, fmt={'MSE': lambda v: f'{v:,.2f}', 'RMSE': lambda v: f'{v:,.2f}', 'R2 score': lambda v: f'{v:.4f}'},
      col_widths=[4.5 * cm, 4 * cm, 4 * cm, 4 * cm])
for ds, mean_key in [('Appliances', 'appliances_mean'), ('Bike Sharing', 'bike_mean')]:
    r = reg.loc[ds]
    mean = facts[mean_key]
    unit = 'Wh' if ds == 'Appliances' else 'rentals per hour'
    P(f'<b>{ds}.</b> The model reached MSE = {r["MSE"]:,.1f} and RMSE = {r["RMSE"]:,.1f} {unit}, i.e. a typical prediction error of about '
      f'{100 * r["RMSE"] / mean:.0f}% of the average target value ({mean:,.1f}). The R<super>2</super> score of {r["R2"]:.3f} means that the model explains '
      f'{100 * r["R2"]:.1f}% of the variance of the target in the test set, which is a <b>{fit_level(r["R2"])}</b> fit; the remaining '
      f'{100 * (1 - r["R2"]):.1f}% comes from non-linear effects, extreme peaks and factors that are not in the data.')
figure('regression_appliances.png', 'Figure 4. Linear Regression - Appliances: actual vs predicted values and residuals.', 15)
figure('regression_bike_sharing.png', 'Figure 5. Linear Regression - Bike Sharing: actual vs predicted values and residuals.', 15)
P('A linear model can only learn straight-line relationships, while energy use and bike demand follow non-linear daily patterns (for example the morning and evening rush hours). '
  'Also, because the data is a time series and a random split was used, the test results can be slightly optimistic compared with predicting the real future.')

# ---- Classification
P('2. Classification results (Logistic Regression and Decision Tree)', H2)
P(f'Neither dataset has a natural binary label, so a target was built with the median as threshold: class 1 = "high" '
  f'(Appliances above {facts["median_appliances"]:.0f} Wh, rentals above {facts["median_bike"]:.0f} per hour) and class 0 = "low". '
  'This gives two almost balanced classes, so accuracy is a fair metric.')
ct = clf[['Accuracy', 'Precision', 'Recall', 'F1']].copy()
ct.index = [f'{a} - {b}' for a, b in ct.index]
ct.index.name = 'Dataset - Model'
table(ct, fmt={c: (lambda v: f'{v:.4f}') for c in ct.columns}, col_widths=[6.5 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])

best_clf = {}
for ds in ['Appliances', 'Bike Sharing']:
    sub = clf.loc[ds]
    best = sub['Accuracy'].idxmax()
    best_clf[ds] = best
    lr = sub.loc['Logistic Regression']
    n_test = int(lr[['TN', 'FP', 'FN', 'TP']].sum())
    P(f'<b>{ds} - Logistic Regression.</b> On {n_test:,} test samples the accuracy is {lr["Accuracy"]:.3f}. '
      f'The confusion matrix shows <b>TP = {int(lr["TP"])}</b> (high correctly detected), <b>TN = {int(lr["TN"])}</b> (low correctly detected), '
      f'<b>FP = {int(lr["FP"])}</b> (false alarms: predicted high but actually low) and <b>FN = {int(lr["FN"])}</b> (misses: predicted low but actually high). '
      f'Precision is {lr["Precision"]:.3f} (when the model says "high" it is right {100 * lr["Precision"]:.1f}% of the time) and '
      f'Recall is {lr["Recall"]:.3f} (it finds {100 * lr["Recall"]:.1f}% of all real "high" periods).')
    dt = sub.loc['Decision Tree']
    diff = dt['Accuracy'] - lr['Accuracy']
    verdict = 'better than' if diff > 0.005 else ('worse than' if diff < -0.005 else 'about the same as')
    P(f'The Decision Tree (max depth 6) has accuracy {dt["Accuracy"]:.3f} and recall {dt["Recall"]:.3f}, which is {verdict} the Logistic Regression '
      f'(accuracy difference {diff:+.3f}).')

figure('confusion_appliances_logistic_regression.png', 'Figure 6. Confusion matrix - Appliances, Logistic Regression.', 8)
figure('confusion_bike_sharing_logistic_regression.png', 'Figure 7. Confusion matrix - Bike Sharing, Logistic Regression.', 8)

P('Precision / Recall trade-off', H3)
P('In this context a <b>false negative</b> (predicting "low" when the real value is "high") is the more costly mistake. For Bike Sharing it means too few bikes at the stations '
  'and lost customers; for Appliances it means missing a consumption peak. A false positive only means some extra preparation or a false alarm. '
  'Therefore <b>Recall</b> is the more important metric here, as long as Precision does not drop too much; the F1-score balances the two. '
  'Raising Recall usually lowers Precision, because the model flags more periods as "high" and more of them turn out to be false alarms.')

# ---- Clustering
P('3. Clustering results (K-Means)', H2)
P('K-Means used standardized, unlabelled features: all sensor and weather columns for Appliances, and hour, temperature, humidity and wind speed for Bike Sharing '
  '(One-Hot columns are not suitable for distance-based clustering).')
figure('elbow_appliances.png', 'Figure 8. Elbow method (left) and Silhouette Score vs K (right) - Appliances.', 15)
figure('elbow_bike.png', 'Figure 9. Elbow method (left) and Silhouette Score vs K (right) - Bike Sharing.', 15)
ct2 = clu.copy()
ct2['Interpretation'] = [f'{sil_level(s)} cluster structure' for s in ct2['Silhouette']]
table(ct2, fmt={'K': lambda v: f'{int(v)}', 'Silhouette': lambda v: f'{v:.4f}'}, col_widths=[4 * cm, 2 * cm, 3 * cm, 6 * cm])
for ds in ['Appliances', 'Bike Sharing']:
    k = int(clu.loc[ds, 'K'])
    s = clu.loc[ds, 'Silhouette']
    P(f'<b>{ds}.</b> K = {k} was chosen by looking at the bend of the inertia curve in the Elbow plot together with the Silhouette plot, '
      f'choosing the largest K in the range 2-6 whose silhouette is within 0.005 of the best value (when several K values are practically tied, the larger K gives a more detailed segmentation at no cost in quality). The final Silhouette Score is <b>{s:.3f}</b>, which indicates '
      f'<b>{sil_level(s)}</b> cluster structure. '
      + ('Clusters overlap noticeably: weather and time of day change gradually, so the groups should be read as a rough segmentation rather than sharply separated groups. '
         if s <= 0.25 else 'The clusters are reasonably compact and separated. '))

figure('clusters_scatter.png', 'Figure 10. K-Means clusters (colour = cluster label). Left: Appliances, T1 vs RH_1. Right: Bike Sharing, temperature vs humidity.', 16)
figure('clusters_bike_hour_temp.png', 'Figure 11. Bike Sharing clusters: hour of the day vs temperature.', 11)

P('Cluster interpretation', H3)
# Appliances profile: show the 10 features that differ most between clusters
spread = (prof_app.max(axis=1) - prof_app.min(axis=1)) / (prof_app.abs().mean(axis=1) + 1e-9)
top_feats = spread.sort_values(ascending=False).head(10).index
pa = prof_app.loc[top_feats].copy()
pa.columns = [f'Cluster {c}' for c in pa.columns]
pa.index.name = 'Appliances: features that differ most'
table(pa, fmt={c: (lambda v: f'{v:.2f}') for c in pa.columns})
tma = tm_app.iloc[:, 0]
P(f'In the Appliances data, the average energy use (not used by K-Means) is highest in cluster {tma.idxmax()} ({tma.max():.1f} Wh) and lowest in cluster {tma.idxmin()} ({tma.min():.1f} Wh). '
  + ('The difference is large, so the groups found from sensors and weather alone are clearly related to consumption.'
     if tma.max() / max(tma.min(), 1e-9) > 1.5 else
     ('The difference is moderate: the groups, which differ mainly in outdoor temperature and humidity, are related to consumption, but only weakly, which fits the weak Silhouette Score.'
      if tma.max() / max(tma.min(), 1e-9) > 1.1 else 'The difference is small, so the groups are only weakly related to consumption.')))

pb = prof_bike.copy()
pb.columns = [f'Cluster {c}' for c in pb.columns]
pb.index.name = 'Bike Sharing: cluster means'
table(pb, fmt={c: (lambda v: f'{v:.2f}') for c in pb.columns})
tmb = tm_bike.iloc[:, 0]
P(f'In the Bike Sharing data, the average demand (not used by K-Means) is highest in cluster {tmb.idxmax()} ({tmb.max():.1f} rentals/hour) and lowest in cluster {tmb.idxmin()} ({tmb.min():.1f}). '
  f'The highest-demand cluster ({tmb.idxmax()}) is centred around hour {prof_bike.loc["hr", str(tmb.idxmax())]:.0f} with a normalized temperature of {prof_bike.loc["temp", str(tmb.idxmax())]:.2f} '
  f'(about {41 * prof_bike.loc["temp", str(tmb.idxmax())]:.0f} C), while the lowest-demand cluster ({tmb.idxmin()}) is centred around hour {prof_bike.loc["hr", str(tmb.idxmin())]:.0f} '
  f'with humidity {prof_bike.loc["hum", str(tmb.idxmin())]:.2f}. So the clusters separate warm daytime hours from humid night and early-morning hours, which matches the demand pattern.')

# ================================================================= IV. CONCLUSION
P('IV. Conclusion', H1)
P('Best-performing model for each task', H2)
best_reg = reg['R2'].idxmax()
bullets([
    f'<b>Regression:</b> Linear Regression worked better on <b>{best_reg}</b> (R<super>2</super> = {reg.loc[best_reg, "R2"]:.3f}, RMSE = {reg.loc[best_reg, "RMSE"]:,.1f}) '
    f'than on {reg["R2"].idxmin()} (R<super>2</super> = {reg["R2"].min():.3f}). Both fits are {"weak to moderate" if reg["R2"].max() < 0.6 else "moderate to strong"}, so a linear model is not enough on its own.',
    f'<b>Classification:</b> the best model by accuracy was <b>{best_clf["Appliances"]}</b> for Appliances '
    f'({clf.loc[("Appliances", best_clf["Appliances"]), "Accuracy"]:.3f}) and <b>{best_clf["Bike Sharing"]}</b> for Bike Sharing '
    f'({clf.loc[("Bike Sharing", best_clf["Bike Sharing"]), "Accuracy"]:.3f}). '
    f'The best classifier also has the higher Recall in both cases (Appliances: {clf.loc[("Appliances", best_clf["Appliances"]), "Recall"]:.3f}, '
    f'Bike Sharing: {clf.loc[("Bike Sharing", best_clf["Bike Sharing"]), "Recall"]:.3f}), which matters because missing a high period is the costly mistake.' if all(
        clf.loc[(d, best_clf[d]), 'Recall'] >= clf.loc[d, 'Recall'].max() - 1e-9 for d in ['Appliances', 'Bike Sharing'])
    else ' Because missing a high period is the costly mistake, Recall should be checked as well as accuracy when choosing the final model.',
    f'<b>Clustering:</b> K-Means with K = {int(clu.loc["Appliances", "K"])} for Appliances (silhouette {clu.loc["Appliances", "Silhouette"]:.3f}) and '
    f'K = {int(clu.loc["Bike Sharing", "K"])} for Bike Sharing (silhouette {clu.loc["Bike Sharing", "Silhouette"]:.3f}).',
])
P('Challenges encountered', H2)
bullets([
    'Right-skewed targets with real peaks, which a linear model handles poorly.',
    'Strong multicollinearity between the temperature sensors and only weak individual correlations with the Appliances target.',
    'No natural binary label: the "high/low" target was created from the median of the continuous target, which is a design choice and a limitation.',
    'Bike Sharing mixes nominal categories with numeric features, which required One-Hot Encoding and a careful choice of features for K-Means.',
    'Time-series data evaluated with a random split, which can make test results optimistic.',
    'Low Silhouette Scores when weather and time of day change gradually and do not form separate groups.',
])
P('Potential next steps', H2)
bullets([
    'Try non-linear models: Random Forest and Gradient Boosting for regression and classification.',
    'Predict a log-transformed target to reduce the skew.',
    'Use a time-based split (train on the past, test on the future) or time-series cross-validation.',
    'Add cyclical (sine/cosine) encoding of the hour and lag features (consumption or demand in previous hours).',
    'Apply PCA before K-Means, try other clustering algorithms (DBSCAN, Gaussian Mixture) and tune the Decision Tree depth with cross-validation.',
])
P('Reproducibility', H2)
P(f'All code, data and results are available in the notebook (<link href="{args.colab_link}" color="blue">Google Colab link</link>)'
  + (f' and in the GitHub repository (<link href="{args.github_link}" color="blue">{args.github_link}</link>).' if args.github_link else '.')
  + ' A fixed random seed (42) is used everywhere, so the numbers in this report can be reproduced exactly.')


# ----------------------------------------------------------------- build
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.HexColor('#777777'))
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, f'ML Capstone Project - page {doc.page}')
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                        topMargin=2.0 * cm, bottomMargin=2.0 * cm,
                        title='Machine Learning Capstone Project Report', author=args.name or 'Student')
doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print('Report written to', OUT)
