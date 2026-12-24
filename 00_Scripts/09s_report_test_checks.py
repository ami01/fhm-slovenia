#!/usr/bin/env python3
"""
09s -- Checks behind single sentences of the report test (Earth Systems and Environment, Sections 4.1, 4.3, 4.5 and 5.4).
=========================================================================================================================
Same sites as 09j (river-flood sites against wind, snow and ice sites, both outside the inventory).
  * the modelled 500-year flood zone (IKPN Q500) as a baseline: all polygons, and only those with an edition date before August 2023;
  * HAND alone on the five spatial folds of 08e;
  * the gain over HAND within blocks of 5, 10 and 20 km;
  * the karst gain without sites where HAND is zero (closed depressions are clipped to zero);
  * the Ljubljanica warning unit, whole and below 300 m.
Output: 09_Analysis/incident_baselines/checks.csv    Run: rapids_env python 00_Scripts/09s_report_test_checks.py (needs openpyxl)
"""
import os, re
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.metrics import roc_auc_score as auc
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, '09j_incident_baselines.py'), encoding='utf-8').read()
ns = {'__file__': os.path.join(HERE, '09j_incident_baselines.py')}
exec(src[:src.index("rng = np.random.default_rng(SEED)")], ns)                      # site selection and sampling of 09j, nothing written
S, C = ns['S'], ns['C']; D = pd.concat([S.assign(y=1), C.assign(y=0)], ignore_index=True); p, rows = 'p_Ensemble_mean', []
add = lambda check, value, note='': rows.append(dict(check=check, value=value, note=note))
pts = gpd.GeoDataFrame(D[['y']], geometry=gpd.points_from_xy(D.x, D.y_m), crs=3794)

q = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'DRSV_IKPN_Q500', 'IKPN_Q500.shp')).to_crs(3794)
dcol = [c for c in q.columns if c.upper().startswith('DATP_ZAC')] or [c for c in q.columns if 'DAT' in c.upper()]; date = pd.to_datetime(q[dcol[0]].astype(str).str[:10].str.replace('/', '-'), errors='coerce')
for name, z in (('all polygons', q), ('edition before August 2023', q[date < '2023-08-01'])):
    hit = D.index.isin(gpd.sjoin(pts, z[['geometry']], predicate='within').index); f, c = hit[D.y == 1].mean(), hit[D.y == 0].mean(); t = np.quantile(D[p][D.y == 0], 1 - c)
    add(f'Q500, {name}: area km2', z.area.sum() / 1e6, f'date field {dcol[0]}'); add(f'Q500, {name}: share of flood sites inside', f); add(f'Q500, {name}: share of comparison sites inside', c)
    add(f'Q500, {name}: ensemble, share of flood sites flagged at the same comparison share', (D[p][D.y == 1] >= t).mean()); add(f'Q500, {name}: ensemble AUC without the sites inside', auc(D.y[~hit], D[p][~hit]))

fp = pd.read_parquet(os.path.join(ROOT, '09_Analysis', 'spatial_cv', '10x', 'fold_predictions.parquet'))
s = pd.concat([pd.read_parquet(os.path.join(ROOT, '03_Samples', '10x', f'samples_{k}.parquet')) for k in ('train', 'test')]); hn = [c for c in s.columns if c.lower() == 'hand'][0]
m = fp.merge(s[['x_3794', 'y_3794', hn]].drop_duplicates(['x_3794', 'y_3794']), on=['x_3794', 'y_3794'], how='left').dropna(subset=[hn])
add('HAND alone, mean AUC over the five spatial folds', np.mean([auc(k.label, -k[hn]) for _, k in m.groupby('fold')])); add('ensemble, mean AUC over the five spatial folds', np.mean([auc(k.label, k.Ensemble_mean) for _, k in m.groupby('fold')]))

G = D.dropna(subset=['hand'])
for km in (5, 10, 20):
    b = (G.x // (km * 1e3)).astype(int).astype(str) + '_' + (G.y_m // (km * 1e3)).astype(int).astype(str); o = np.array([((k.y == 1).sum() * (k.y == 0).sum(), auc(k.y, k[p]), auc(k.y, -k.hand)) for _, k in G.groupby(b) if k.y.nunique() == 2])
    add(f'gain over HAND within {km} km blocks (pair weights)', np.average(o[:, 1] - o[:, 2], weights=o[:, 0]), f'{len(o)} blocks')

u = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'geo_static.json')).to_crs(3794); G = G.assign(unit=gpd.sjoin(pts.loc[G.index], u[['ime', 'geometry']], predicate='within').ime.groupby(level=0).first().reindex(G.index))
k = G[G.unit.isin(['Kras', 'Reka', 'Kraška Ljubljanica', 'Krka', 'Kolpa'])]; add('karst: share of flood sites with HAND = 0', (k.hand[k.y == 1] == 0).mean()); add('karst: share of comparison sites with HAND = 0', (k.hand[k.y == 0] == 0).mean())
add('karst: gain over HAND, all sites', auc(k.y, k[p]) - auc(k.y, -k.hand)); k = k[k.hand > 0]; add('karst: gain over HAND without zero-HAND sites', auc(k.y, k[p]) - auc(k.y, -k.hand))
for name, k in (('Ljubljanica', G[G.unit == 'Ljubljanica']), ('Ljubljanica below 300 m', G[(G.unit == 'Ljubljanica') & (G.elev < 300)])):
    n = f'{int((k.y == 1).sum())} flood, {int((k.y == 0).sum())} comparison sites'; add(f'{name}: ensemble AUC', auc(k.y, k[p]), n); add(f'{name}: HAND AUC', auc(k.y, -k.hand), n)
o = pd.DataFrame(rows); o['value'] = o.value.astype(float).round(4); o.to_csv(os.path.join(ROOT, '09_Analysis', 'incident_baselines', 'checks.csv'), index=False); print(o.to_string())
