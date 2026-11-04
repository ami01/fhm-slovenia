"""
09p — Predictor profile of the two regime-transfer failures (leave-one-regime-out, ensemble, national threshold 0.57):
  Dinaric karst  flood samples the withheld-regime ensemble missed vs detected
  sub-Pannonian  non-flood samples it flagged vs did not flag
    python 00_Scripts/09p_regime_failure_profile.py
Reads 09_Analysis/transfer_v2/regime/fold_predictions.parquet and samples the corrected predictor stack (01_Input_Features_v2)
at each sample location. Writes 09_Analysis/transfer_v2/regime/failure_profile.csv (medians and class shares per group).
"""
import os
import numpy as np, pandas as pd, rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, '09_Analysis', 'transfer_v2', 'regime')
THR = 0.57
SOIL = {0: 'non-soil and artificial', 2: 'rendzina', 3: 'brown calcareous', 5: 'eutric brown', 9: 'alluvial and colluvial',
        11: 'pseudogley', 12: 'gley and peat'}
LITHO = {0: 'Quaternary loose sediments', 1: 'organic and peat deposits'}

P = pd.read_parquet(os.path.join(REG, 'fold_predictions.parquet'))
P = P[P.fold.isin(['Dinaric karst', 'sub-Pannonian'])].copy()
for name, f in (('hand', 'hand'), ('elevation', 'elevation'), ('dist_river', 'Distance_to_River'), ('soil', 'Pedoloska_grouped'),
                ('litho', 'lito_poly_250_d96_grouped')):
    with rasterio.open(os.path.join(ROOT, '01_Input_Features_v2', f + '.tif')) as d:
        a = d.read(1)
        r, c = rasterio.transform.rowcol(d.transform, P.x_3794.values, P.y_3794.values)
        P[name] = a[np.asarray(r), np.asarray(c)]
P['flagged'] = P.Ensemble_mean >= THR

groups = {('Dinaric karst', 'flood, missed'): (P.fold == 'Dinaric karst') & (P.label == 1) & ~P.flagged,
          ('Dinaric karst', 'flood, detected'): (P.fold == 'Dinaric karst') & (P.label == 1) & P.flagged,
          ('sub-Pannonian', 'non-flood, flagged'): (P.fold == 'sub-Pannonian') & (P.label == 0) & P.flagged,
          ('sub-Pannonian', 'non-flood, not flagged'): (P.fold == 'sub-Pannonian') & (P.label == 0) & ~P.flagged}
rows = []
for (reg, grp), m in groups.items():
    g = P[m]
    r = dict(regime=reg, group=grp, n=len(g), hand_median=g.hand.median(), elevation_median=g.elevation.median(),
             dist_river_median=g.dist_river.median(),
             alluvial_or_gley_share=g.soil.isin([9, 12]).mean(), brown_or_rendzina_share=g.soil.isin([2, 3, 5]).mean(),
             quaternary_or_peat_share=g.litho.isin([0, 1]).mean())
    r.update({f'soil_{k}': (g.soil == k).mean() for k in SOIL})
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(REG, 'failure_profile.csv'), index=False)
print(out[['regime', 'group', 'n', 'hand_median', 'elevation_median', 'alluvial_or_gley_share', 'brown_or_rendzina_share',
           'quaternary_or_peat_share']].round(3).to_string(index=False))
