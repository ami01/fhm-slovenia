#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09g -- Per-catchment CSI of the delivered BINARY maps, over every cell.

09d/09f score the models at the held-out sample points, which are balanced 1:1
by construction.  That is the right basis for comparing learners, but it is not
what a user of the published map experiences: they open a binary raster and
overlay it on the terrain, at the landscape's true base rate of 5.65 % flood.

This evaluates the delivered product directly -- 07_Classified_Maps/<size>/
FSM_<model>_binary.tif against the inventory raster -- over *all* valid cells in
each of the 227 gauge catchments.  No sampling, no threshold choice: the maps
have already been thresholded, so this measures the artefact as shipped.

CSI here is therefore not comparable with the ~0.92 in the validation table and
should not be read as a contradiction of it.  The balanced figure answers "how
well does this learner separate the classes"; this answers "how much of what the
map calls flood-prone is actually mapped flood, and how much mapped flood did it
find".  POD and FAR are reported alongside so the two failure directions are
separable rather than collapsed into one number.

Cells are counted with a single bincount over
    catchment_index * 4 + 2 * truth + prediction
so each model costs one pass over the grid rather than 227 masks.

Outputs -> 09_Analysis/catchment_binary/
    catchment_binary_csi.csv    per catchment x model: TP/FP/FN/TN, CSI, POD, FAR
    national_binary_csi.csv     same, aggregated nationally
    map_binary_csi.png          choropleth, ensemble
    chart_binary_vs_balanced.png
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import rasterize
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = os.environ.get('MAP_SIZE', '10x')
CLSF = os.path.join(ROOT, '07_Classified_Maps', SIZE)
TRUTH = os.path.join(ROOT, '01_Input_Features', 'Flooded_NoFlood.tif')
OUT = os.path.join(ROOT, '09_Analysis', 'catchment_binary')
os.makedirs(OUT, exist_ok=True)
MODELS = ['RF', 'XGBoost', 'CatBoost', 'DNN', 'Ensemble_mean']
FIG_W, DPI = 6.5, 300
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'savefig.dpi': DPI})

with rasterio.open(TRUTH) as ds:
    tf, H, W, nod_t = ds.transform, ds.height, ds.width, ds.nodata
    truth = ds.read(1)
valid_t = truth != nod_t
print('grid %dx%d | inventory flood cells %d (%.2f%% of valid)'
      % (H, W, int((truth == 1).sum()), 100 * (truth == 1).sum() / valid_t.sum()), flush=True)

cat = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'CN_zonal_stats_227catchments.gpkg')).to_crs(3794)
cat = cat.reset_index(drop=True)
cat['idx'] = np.arange(1, len(cat) + 1)          # 0 reserved for "outside"
cid = rasterize([(g, i) for g, i in zip(cat.geometry, cat.idx)],
                out_shape=(H, W), transform=tf, fill=0, dtype='int32')
print('catchment cells: %d (%.1f%% of valid)'
      % (int((cid > 0).sum()), 100 * ((cid > 0) & valid_t).sum() / valid_t.sum()), flush=True)

NC = len(cat) + 1
rows, nat = [], []
for m in MODELS:
    with rasterio.open(os.path.join(CLSF, 'FSM_%s_binary.tif' % m)) as ds:
        pred = ds.read(1); nod_p = ds.nodata
    ok = valid_t & (pred != nod_p) & (cid > 0)
    t = (truth[ok] == 1).astype(np.int64)
    p = (pred[ok] == 1).astype(np.int64)
    c = cid[ok].astype(np.int64)
    del pred
    counts = np.bincount(c * 4 + 2 * t + p, minlength=NC * 4).reshape(NC, 4)
    # columns: 0=TN(t0p0) 1=FP(t0p1) 2=FN(t1p0) 3=TP(t1p1)
    TN, FP, FN, TP = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]
    gTP, gFP, gFN, gTN = TP.sum(), FP.sum(), FN.sum(), TN.sum()
    nat.append(dict(model=m, TP=int(gTP), FP=int(gFP), FN=int(gFN), TN=int(gTN),
                    CSI=gTP / (gTP + gFP + gFN), POD=gTP / (gTP + gFN),
                    FAR=gFP / (gTP + gFP),
                    prevalence=(gTP + gFN) / (gTP + gFP + gFN + gTN)))
    print('  %-14s national CSI=%.4f  POD=%.4f  FAR=%.4f'
          % (m, nat[-1]['CSI'], nat[-1]['POD'], nat[-1]['FAR']), flush=True)
    for k in range(1, NC):
        tot = TP[k] + FP[k] + FN[k] + TN[k]
        if tot == 0:
            continue
        den = TP[k] + FP[k] + FN[k]
        rows.append(dict(CATCH_ID=int(cat.loc[k - 1, 'CATCH_ID']),
                         name=cat.loc[k - 1, 'CATCH_NAME'], model=m,
                         n_cells=int(tot), TP=int(TP[k]), FP=int(FP[k]),
                         FN=int(FN[k]), TN=int(TN[k]),
                         CSI=TP[k] / den if den else np.nan,
                         POD=TP[k] / (TP[k] + FN[k]) if (TP[k] + FN[k]) else np.nan,
                         FAR=FP[k] / (TP[k] + FP[k]) if (TP[k] + FP[k]) else np.nan,
                         prevalence=(TP[k] + FN[k]) / tot,
                         cn_avg=cat.loc[k - 1, 'CN_povprec_mean'],
                         coverage_ok=bool(cat.loc[k - 1, 'coverage_ok'])))
    del t, p, c, counts

d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, 'catchment_binary_csi.csv'), index=False)
n = pd.DataFrame(nat); n.to_csv(os.path.join(OUT, 'national_binary_csi.csv'), index=False)
print('\n' + n.round(4).to_string(index=False), flush=True)

e = d[d.model == 'Ensemble_mean']
haspos = e[e.TP + e.FN > 0]
print('\ncatchments with any inventory flood: %d of %d' % (len(haspos), len(e)), flush=True)
print('per-catchment ensemble CSI: min %.3f median %.3f max %.3f'
      % (haspos.CSI.min(), haspos.CSI.median(), haspos.CSI.max()), flush=True)
print('per-catchment POD: median %.3f | FAR: median %.3f'
      % (haspos.POD.median(), haspos.FAR.median()), flush=True)

u = cat.merge(e[['CATCH_ID', 'CSI', 'POD', 'FAR', 'prevalence']], on='CATCH_ID', how='left')
fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 1.9), layout='constrained')
for ax, col, cm in zip(axes, ['CSI', 'POD', 'FAR'], ['RdYlGn', 'Blues', 'Oranges']):
    u.plot(column=col, ax=ax, cmap=cm, edgecolor='white', linewidth=0.15, legend=True,
           missing_kwds={'color': '#e0e0e0'}, legend_kwds={'shrink': 0.55})
    ax.set_title(col, fontsize=8, fontweight='bold'); ax.axis('off')
fig.suptitle('Delivered binary ensemble map, per catchment, all cells at true prevalence',
             fontsize=9, fontweight='bold')
fig.savefig(os.path.join(OUT, 'map_binary_csi.png'), dpi=DPI); plt.close(fig)
print('\nSaved -> 09_Analysis/catchment_binary/', flush=True)
