#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09q -- Site table of the civil-protection flood reports, for the report map (Fig. 8 of the
Natural Hazards version) and the exposure check (stage 09r).

Same screening as 09i: placeholder coordinates (reused >= 20 times) removed, one row
per (site, hazard), the August 2023 flag set if any report at the site fell in
3-19 August 2023, wind/snow/ice sites that never carried a flood report as the
comparison class.  Each site gets the inventory value, the ensemble probability and
the screening-threshold flag at its cell.

The output holds exact intervention coordinates, which the Administration for Civil
Protection releases on request only, so it is written OUTSIDE the tracked tree
(00_External_Data/ is git-ignored) and figures aggregate it before display.

Output -> 00_External_Data/exposure/report_sites.parquet
"""
import os, sys
import numpy as np, pandas as pd, rasterio
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = os.path.join(ROOT, '00_External_Data', 'Events_natural-disasters_2005-2026_all-atts.xlsx')
REF = os.path.join(ROOT, '01_Input_Features', 'Flooded_NoFlood.tif')
PROB = os.path.join(ROOT, '06_Probability_Maps', '10x', 'FSM_Ensemble_mean_probability.tif')
THR = os.path.join(ROOT, '08_Validation', 'threshold_summary.csv')
OUT = os.path.join(ROOT, '00_External_Data', 'exposure', 'report_sites.parquet')

HAZARDS = {'poplave ob vodotokih': 'riverine', 'poplave meteorne vode': 'pluvial',
           'poplave zaradi dviga podtalnice, kanalizacijskih vod': 'groundwater/sewer'}
CONTROL = ['Močan veter', 'Visok sneg', 'Žled']
AUG23 = ('2023-08-03', '2023-08-20')
PLACEHOLDER_N = 20

ev = pd.read_excel(XLSX, usecols=['NastanekDatumCas', 'WGSLat', 'WGSLon', 'SkupinaDogodka', 'Dogodek'])
ev = ev.dropna(subset=['WGSLat', 'WGSLon'])
ev['key'] = ev.WGSLat.round(5).astype(str) + ',' + ev.WGSLon.round(5).astype(str)

fl = ev[ev.Dogodek.isin(HAZARDS)].copy()
fl = fl[fl.key.map(fl.key.value_counts()) < PLACEHOLDER_N]
fl['aug23'] = fl.NastanekDatumCas.between(*AUG23, inclusive='left')
sites = (fl.groupby(['key', 'Dogodek'])
           .agg(lat=('WGSLat', 'first'), lon=('WGSLon', 'first'), aug23=('aug23', 'any'))
           .reset_index())
sites['hazard'] = sites.Dogodek.map(HAZARDS)

ct = ev[ev.SkupinaDogodka.isin(CONTROL)]
ct = ct[ct.key.map(ct.key.value_counts()) < PLACEHOLDER_N].drop_duplicates('key')
ct = ct[~ct.key.isin(set(ev.loc[ev.SkupinaDogodka == 'Poplave', 'key']))]
ct = pd.DataFrame({'key': ct.key, 'lat': ct.WGSLat, 'lon': ct.WGSLon, 'aug23': False,
                   'hazard': 'control'})

tab = pd.concat([sites[['key', 'lat', 'lon', 'aug23', 'hazard']], ct], ignore_index=True)
tr = Transformer.from_crs(4326, 3794, always_xy=True)
tab['x'], tab['y'] = tr.transform(tab.lon.values, tab.lat.values)


def sample(path):
    with rasterio.open(path) as ds:
        a = ds.read(1); nd = ds.nodata
        r, c = rasterio.transform.rowcol(ds.transform, tab.x.values, tab.y.values)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
    v = np.full(len(tab), np.nan)
    v[ok] = a[r[ok], c[ok]]
    if nd is not None:
        v[v == nd] = np.nan
    return v


tab['inv'] = sample(REF)
tab['p_ens'] = sample(PROB)
tab = tab[tab.inv.notna() & tab.p_ens.notna()].reset_index(drop=True)
t = pd.read_csv(THR).set_index('Model').CSI_threshold['Ensemble_mean']
tab['flagged'] = tab.p_ens >= t
tab.drop(columns=['key', 'lat', 'lon']).to_parquet(OUT, index=False)

riv_out = (tab.hazard == 'riverine') & (tab.inv == 0)
print('sites written: %d  (riverine outside inventory %d, of which Aug 2023 %d; control %d)'
      % (len(tab), riv_out.sum(), (riv_out & tab.aug23).sum(), (tab.hazard == 'control').sum()))
print('flagged: riverine outside %.3f, control %.3f  (threshold %.2f)'
      % (tab.flagged[riv_out].mean(), tab.flagged[tab.hazard == 'control'].mean(), t))
