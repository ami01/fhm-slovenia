#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09d -- Model skill per ARSO hydrological warning unit.

The paper's central result is that hold-out skill and spatial transferability are
different things, but it states this only in aggregate: AUC 0.994 on a random
hold-out against 0.966 under 50 km block CV.  That tells a user the map degrades
out of sample; it does not tell them *where* the map can be trusted.

This disaggregates the held-out skill onto the 26 units ARSO actually issues
hydrological warnings on (geo_static.json), which are catchments -- Mura,
Savinja, Zgornja Sava, Kraska Ljubljanica -- not administrative areas.  So the
partition is simultaneously hydrologically coherent and operationally native to
the agency that would deploy the product.

Two thresholds are reported per unit and the distinction matters:

  CSI_nat  -- the NATIONAL CSI-optimal threshold (stage 07) applied locally.
              This is what a user of the published map actually gets.
  CSI_loc  -- the threshold re-optimised within the unit.
              The gap CSI_loc - CSI_nat measures how badly the single national
              threshold is miscalibrated for that unit, which is the spatial
              face of the balanced-vs-population threshold problem.

Probabilities are resampled from the national probability rasters at the test
points, exactly as stage 07 does, so numbers are comparable with the published
validation table rather than being a re-inference.

Units with too few flood positives cannot support a stable CSI; MIN_POS gates
them and they are reported as NaN with their support, never silently dropped.

Outputs -> 09_Analysis/arso_units/
    arso_unit_skill.csv          per unit x model
    arso_unit_support.csv        n, positives, prevalence, area
    map_csi_ensemble.png         choropleth of CSI (ensemble)
    map_threshold_gap.png        choropleth of CSI_loc - CSI_nat
    chart_skill_vs_prevalence.png
"""
import os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd, rasterio
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = os.environ.get('MAP_SIZE', '10x')
PROB = os.path.join(ROOT, '06_Probability_Maps', SIZE)
OUT  = os.path.join(ROOT, '09_Analysis', 'arso_units')
os.makedirs(OUT, exist_ok=True)
MODELS = ['RF', 'XGBoost', 'CatBoost', 'DNN', 'Ensemble_mean']
MIN_POS = 100          # below this a per-unit CSI is not reported
NODATA_IN = -9999.0
FIG_W, DPI = 6.5, 300
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9.5, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'figure.titlesize': 10.5, 'savefig.dpi': DPI})

thr = pd.read_csv(os.path.join(ROOT, '08_Validation', SIZE, 'threshold_summary.csv'))
NAT_THR = dict(zip(thr.Model, thr.CSI_threshold))

df = pd.read_csv(os.path.join(ROOT, '03_Samples', 'samples_test_10x.csv'),
                 usecols=['label', 'x_3794', 'y_3794'])
y_true = df['label'].values.astype(int)
xs, ys = df.x_3794.values, df.y_3794.values
print('test samples: %d' % len(df), flush=True)

probs = {}
for m in MODELS:
    with rasterio.open(os.path.join(PROB, 'FSM_%s_probability.tif' % m)) as ds:
        tf = ds.transform
        cols = np.clip(np.floor((xs - tf.c) / tf.a).astype(int), 0, ds.width - 1)
        rows = np.clip(np.floor((ys - tf.f) / tf.e).astype(int), 0, ds.height - 1)
        arr = ds.read(1); p = arr[rows, cols].astype(np.float64); del arr
    p[p == NODATA_IN] = np.nan
    probs[m] = p
    print('  sampled %s' % m, flush=True)
valid = np.all([~np.isnan(probs[m]) for m in MODELS], axis=0)

units = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'geo_static.json')).to_crs(3794)
units['area_km2'] = units.geometry.area / 1e6
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xs, ys), crs=3794)
j = gpd.sjoin(pts, units[['ime', 'geometry']], how='left', predicate='within')
j = j[~j.index.duplicated(keep='first')].reindex(pts.index)
unit_of = j['ime'].values
print('unmatched points: %d' % pd.isna(unit_of).sum(), flush=True)


def csi_at(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
    return tp / (tp + fp + fn + 1e-10)


rows_out, sup = [], []
for name in sorted(units['ime']):
    sel = (unit_of == name) & valid
    y = y_true[sel]
    n, npos = len(y), int(y.sum())
    sup.append(dict(unit=name, n=n, positives=npos, negatives=n - npos,
                    prevalence=npos / n if n else np.nan,
                    area_km2=float(units.loc[units.ime == name, 'area_km2'].iloc[0])))
    for m in MODELS:
        p = probs[m][sel]
        rec = dict(unit=name, model=m, n=n, positives=npos)
        if npos >= MIN_POS and (n - npos) >= MIN_POS:
            t_nat = NAT_THR.get('Ensemble_mean' if m == 'Ensemble_mean' else m, 0.5)
            rec['AUC'] = roc_auc_score(y, p)
            rec['CSI_nat'] = csi_at(y, p, t_nat)
            rec['F1_nat'] = f1_score(y, (p >= t_nat).astype(int))
            rec['Kappa_nat'] = cohen_kappa_score(y, (p >= t_nat).astype(int))
            grid = np.linspace(0.05, 0.95, 91)
            cs = [csi_at(y, p, t) for t in grid]
            k = int(np.argmax(cs))
            rec['CSI_loc'] = cs[k]; rec['thr_loc'] = grid[k]; rec['thr_nat'] = t_nat
            rec['thr_gap'] = grid[k] - t_nat
            rec['csi_gap'] = cs[k] - rec['CSI_nat']
            rec['reported'] = True
        else:
            rec['reported'] = False
        rows_out.append(rec)

skill = pd.DataFrame(rows_out); support = pd.DataFrame(sup)
skill.to_csv(os.path.join(OUT, 'arso_unit_skill.csv'), index=False)
support.to_csv(os.path.join(OUT, 'arso_unit_support.csv'), index=False)
print('\nunits reported: %d of %d (MIN_POS=%d)' %
      (skill[skill.model == 'RF'].reported.sum(), len(units), MIN_POS), flush=True)

ens = skill[(skill.model == 'Ensemble_mean')].set_index('unit')
u = units.merge(ens.reset_index()[['unit', 'AUC', 'CSI_nat', 'CSI_loc', 'csi_gap', 'positives']],
                left_on='ime', right_on='unit', how='left')

for col, ttl, fn, cmap in [
        ('CSI_nat', 'Ensemble CSI per ARSO warning unit\n(national threshold applied locally)',
         'map_csi_ensemble.png', 'RdYlGn'),
        ('csi_gap', 'CSI recoverable by re-optimising the threshold within each unit',
         'map_threshold_gap.png', 'OrRd')]:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 0.62), layout='constrained')
    u.plot(column=col, ax=ax, cmap=cmap, edgecolor='white', linewidth=0.4,
           legend=True, missing_kwds={'color': '#d9d9d9', 'edgecolor': 'white',
                                      'hatch': '///', 'label': 'too few positives'},
           legend_kwds={'shrink': 0.7, 'label': col})
    ax.set_title(ttl, fontsize=9, fontweight='bold'); ax.axis('off')
    fig.savefig(os.path.join(OUT, fn), dpi=DPI); plt.close(fig)
    print('  wrote %s' % fn, flush=True)

r = skill[skill.reported].merge(support, on='unit')
fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.8), layout='constrained')
for ax, (xcol, xlab) in zip(axes, [('prevalence', 'flood prevalence in unit'),
                                   ('area_km2', 'unit area (km$^2$)')]):
    for m, c in zip(MODELS, ['#2196F3', '#FF5722', '#4CAF50', '#FF9800', '#9C27B0']):
        s = r[r.model == m]
        ax.scatter(s[xcol], s['CSI_nat'], s=12, alpha=0.75, label=m, color=c, edgecolor='none')
    ax.set_xlabel(xlab, fontsize=7.5); ax.set_ylabel('CSI (national threshold)', fontsize=7.5)
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=5.6, loc='lower right', ncol=1)
fig.suptitle('Per-unit skill against unit prevalence and size', fontsize=9.5, fontweight='bold')
fig.savefig(os.path.join(OUT, 'chart_skill_vs_prevalence.png'), dpi=DPI); plt.close(fig)

show = ens.reset_index()[['unit', 'positives', 'AUC', 'CSI_nat', 'CSI_loc', 'thr_loc', 'csi_gap']]
print('\n' + show.sort_values('CSI_nat').to_string(index=False), flush=True)
print('\nSaved -> 09_Analysis/arso_units/', flush=True)
