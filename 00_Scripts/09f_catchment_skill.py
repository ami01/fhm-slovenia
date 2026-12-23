#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09f -- Per-catchment skill over the 227 gauge catchments, with bootstrap CIs.

09d disaggregates skill onto the 26 ARSO warning units, which all carry ample
support.  This goes finer -- 227 gauge-connected catchments, median 74 km2 -- at
the cost of support: 30 catchments contain no flood positives at all and only 85
clear 200.  A plain CSI table at this resolution would present a catchment with
40 positives and one with 10,000 as equally authoritative.

Rather than impose a hard cutoff and discard real information, every catchment
that clears a minimal floor gets a bootstrap 95 % interval, so interval width
carries the reliability.  Catchments with no positives are reported as NaN with
their support, never silently dropped.

The second half asks what the per-catchment skill is a function of.  CN is
already attached to these catchments and is independent of both the models and
the inventory, so `CSI ~ CN` tests whether the map degrades where runoff
potential is high -- a different question from 09e, which asked whether the map
*agrees* with CN.

Outputs -> 09_Analysis/catchment_skill/
    catchment_skill.csv            per catchment x model, with CIs
    map_csi_227.png                choropleth, low-support catchments hatched
    chart_csi_vs_covariates.png    CSI against CN, prevalence, area, support
    skill_covariate_correlations.csv
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd, rasterio
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = os.environ.get('MAP_SIZE', '10x')
PROB = os.path.join(ROOT, '06_Probability_Maps', SIZE)
OUT  = os.path.join(ROOT, '09_Analysis', 'catchment_skill')
os.makedirs(OUT, exist_ok=True)
MODELS = ['RF', 'XGBoost', 'CatBoost', 'DNN', 'Ensemble_mean']
MIN_POS, MIN_NEG, N_BOOT = 30, 30, 500
NODATA_IN = -9999.0
FIG_W, DPI = 6.5, 300
rng = np.random.default_rng(42)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'savefig.dpi': DPI})

thr = pd.read_csv(os.path.join(ROOT, '08_Validation', SIZE, 'threshold_summary.csv'))
NAT = dict(zip(thr.Model, thr.CSI_threshold))

df = pd.read_csv(os.path.join(ROOT, '03_Samples', 'samples_test_10x.csv'),
                 usecols=['label', 'x_3794', 'y_3794'])
y_all = df.label.values.astype(int); xs, ys = df.x_3794.values, df.y_3794.values

probs = {}
for m in MODELS:
    with rasterio.open(os.path.join(PROB, 'FSM_%s_probability.tif' % m)) as ds:
        tf = ds.transform
        c = np.clip(np.floor((xs - tf.c) / tf.a).astype(int), 0, ds.width - 1)
        r = np.clip(np.floor((ys - tf.f) / tf.e).astype(int), 0, ds.height - 1)
        a = ds.read(1); p = a[r, c].astype(np.float64); del a
    p[p == NODATA_IN] = np.nan; probs[m] = p
valid = np.all([~np.isnan(probs[m]) for m in MODELS], axis=0)
print('test points: %d (valid %d)' % (len(df), valid.sum()), flush=True)

cat = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'CN_zonal_stats_227catchments.gpkg')).to_crs(3794)
cat['area_km2'] = cat.geometry.area / 1e6
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xs, ys), crs=3794)
j = gpd.sjoin(pts, cat[['CATCH_ID', 'geometry']], how='left', predicate='within')
j = j[~j.index.duplicated(keep='first')].reindex(pts.index)
cid = j['CATCH_ID'].values
print('unmatched points: %d' % pd.isna(cid).sum(), flush=True)


def csi(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return tp / (tp + fp + fn + 1e-10)


rows = []
for _, c in cat.iterrows():
    sel = (cid == c.CATCH_ID) & valid
    y = y_all[sel]; n = len(y); npos = int(y.sum()); nneg = n - npos
    base = dict(CATCH_ID=c.CATCH_ID, name=c.CATCH_NAME, area_km2=c.area_km2,
                n=n, positives=npos, negatives=nneg,
                prevalence=npos / n if n else np.nan,
                cn_avg=c.CN_povprec_mean, cn_range=c.CN_range_mean,
                coverage_ok=bool(c.coverage_ok), region=c.REGION)
    for m in MODELS:
        rec = dict(base, model=m)
        if npos >= MIN_POS and nneg >= MIN_NEG:
            p = probs[m][sel]; t = NAT.get(m, 0.5)
            pred = (p >= t).astype(int)
            rec['CSI'] = csi(y, pred)
            try:
                rec['AUC'] = roc_auc_score(y, p)
            except ValueError:
                rec['AUC'] = np.nan
            bs = np.empty(N_BOOT)
            for b in range(N_BOOT):
                k = rng.integers(0, n, n)
                bs[b] = csi(y[k], pred[k])
            rec['CSI_lo'], rec['CSI_hi'] = np.percentile(bs, [2.5, 97.5])
            rec['CSI_ci_width'] = rec['CSI_hi'] - rec['CSI_lo']
            rec['reported'] = True
        else:
            rec['reported'] = False
        rows.append(rec)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, 'catchment_skill.csv'), index=False)
e = d[d.model == 'Ensemble_mean']
print('\nreported: %d of %d catchments (>=%d pos and >=%d neg)'
      % (int(e.reported.sum()), len(cat), MIN_POS, MIN_NEG), flush=True)
print('zero-positive catchments: %d' % int((e.positives == 0).sum()), flush=True)
r = e[e.reported]
print('CSI: min %.3f  median %.3f  max %.3f' % (r.CSI.min(), r.CSI.median(), r.CSI.max()), flush=True)
print('bootstrap CI width: median %.3f  max %.3f' % (r.CSI_ci_width.median(), r.CSI_ci_width.max()), flush=True)

# choropleth
u = cat.merge(e[['CATCH_ID', 'CSI', 'CSI_ci_width', 'positives']], on='CATCH_ID', how='left')
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 0.60), layout='constrained')
u.plot(column='CSI', ax=ax, cmap='RdYlGn', edgecolor='white', linewidth=0.25, legend=True,
       missing_kwds={'color': '#d9d9d9', 'edgecolor': 'white', 'hatch': '///',
                     'label': 'support < %d positives' % MIN_POS},
       legend_kwds={'shrink': 0.65, 'label': 'Ensemble CSI'})
ax.set_title('Ensemble CSI per gauge catchment (%d of %d reportable)'
             % (int(e.reported.sum()), len(cat)), fontsize=9, fontweight='bold')
ax.axis('off')
fig.savefig(os.path.join(OUT, 'map_csi_227.png'), dpi=DPI); plt.close(fig)

# what does skill depend on?
cors = []
fig, axes = plt.subplots(1, 4, figsize=(FIG_W, 2.1), layout='constrained')
for ax, (col, lab) in zip(axes, [('cn_avg', 'CN (AMC II)'), ('prevalence', 'flood prevalence'),
                                 ('area_km2', 'area (km$^2$)'), ('positives', 'n positives')]):
    s = r[r[col].notna()]
    ax.scatter(s[col], s.CSI, s=9, alpha=0.7, color='#2196F3', edgecolor='none')
    rho, pv = spearmanr(s[col], s.CSI)
    cors.append(dict(covariate=lab, column=col, n=len(s), spearman_rho=rho, p=pv))
    ax.set_title('%s\n$\\rho$=%+.2f (p=%.1g)' % (lab, rho, pv), fontsize=7.5)
    ax.set_xlabel(lab, fontsize=7); ax.grid(alpha=0.3)
    if col in ('area_km2', 'positives'):
        ax.set_xscale('log')
axes[0].set_ylabel('Ensemble CSI', fontsize=7.5)
fig.suptitle('What per-catchment skill depends on', fontsize=9.5, fontweight='bold')
fig.savefig(os.path.join(OUT, 'chart_csi_vs_covariates.png'), dpi=DPI); plt.close(fig)
pd.DataFrame(cors).to_csv(os.path.join(OUT, 'skill_covariate_correlations.csv'), index=False)
print('\n' + pd.DataFrame(cors).round(4).to_string(index=False), flush=True)
print('\nSaved -> 09_Analysis/catchment_skill/', flush=True)
