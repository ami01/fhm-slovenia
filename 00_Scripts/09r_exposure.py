#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09r -- Exposure and social vulnerability in terrain the map flags but the national
flood-hazard inventory does not cover (Natural Hazards version, 2026-12-02).

Question.  The screening map flags about twice the inventory area (946 km2 of the
ensemble's 2 064 km2 lie outside it).  How many buildings and people sit on that
unmapped flagged terrain, who are they, and is the exposure real?

Classes (at each building's representative point, 12.5 m grid):
    A  inside the inventory (the officially mapped flood-hazard area)
    B  outside the inventory but flagged by the ensemble screening map
    C  neither
Stricter variants of B: flagged at the prevalence threshold (0.885), and flagged by
at least three of the four learners.

Data (all open):
    buildings      OpenStreetMap, Geofabrik extract (gis_osm_buildings_a_free); Slovenian
                   OSM buildings were imported from the GURS building cadastre
    population     Eurostat/GISCO Census 2021 grid, 1 km, V3 (final; 22 Jan 2025):
                   total, under 15, 65 and over
    facilities     OSM points/polygons: hospital, clinic, school, kindergarten,
                   nursing_home, fire_station, police
    reports        civil-protection river-flood sites (stage 09q), wind/snow/ice sites as
                   the comparison class

Population is allocated to buildings dasymetrically: each census cell's counts are
split over the residential-type buildings whose point falls in it, in proportion to
footprint area; cells with population but no such building keep it at the cell centre.

Independent check.  Interventions are dispatched to buildings and roads, so the rate
of river-flood reports per 1 000 buildings in each class, against the same rate for
wind/snow/ice reports, tests whether class B buildings flood more often than class C
buildings with the same reporting process.

Outputs -> 09_Analysis/exposure/ (aggregates only; no site coordinates)
    summary.csv, by_unit.csv, facilities.csv, report_rates.csv, notes.txt
"""
import os, re, time, warnings, zipfile
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, '00_External_Data', 'exposure')
OSMZ = os.path.join(EXP, 'osm', 'slovenia-latest-free.gpkg.zip')
CENSUS = os.path.join(EXP, 'census2021', 'Eurostat_Census-GRID_2021_V3', 'ESTAT_Census_2021_V3.parquet')
SITES = os.path.join(EXP, 'report_sites.parquet')
REF = os.path.join(ROOT, '01_Input_Features', 'Flooded_NoFlood.tif')
PROB = os.path.join(ROOT, '06_Probability_Maps', '10x', 'FSM_%s_probability.tif')
THR = os.path.join(ROOT, '08_Validation', 'threshold_summary.csv')
UNITS = os.path.join(ROOT, '00_External_Data', 'geo_static.json')
OUT = os.path.join(ROOT, '09_Analysis', 'exposure')
os.makedirs(OUT, exist_ok=True)
PREV_THR = 0.885
NONRES = {'garage', 'garages', 'shed', 'roof', 'carport', 'hut', 'cabin', 'barn', 'stable',
          'cowshed', 'farm_auxiliary', 'greenhouse', 'industrial', 'warehouse', 'service',
          'transformer_tower', 'bunker', 'ruins', 'construction', 'container', 'kiosk',
          'toilets', 'chapel', 'church', 'shrine', 'storage_tank', 'silo', 'parking',
          'garbage_shed', 'bridge', 'water_tower', 'tower'}
t0 = time.time()
notes = []


def note(s):
    print(s, flush=True); notes.append(s)


# ── OSM layers ───────────────────────────────────────────────────────────────
gpkg = os.path.join(EXP, 'osm', 'slovenia-latest-free.gpkg')
if not os.path.exists(gpkg):
    with zipfile.ZipFile(OSMZ) as z:
        name = [n for n in z.namelist() if n.endswith('.gpkg')][0]
        z.extract(name, os.path.join(EXP, 'osm'))
        os.replace(os.path.join(EXP, 'osm', name), gpkg)
import pyogrio
layers = [l[0] for l in pyogrio.list_layers(gpkg)]
note('OSM layers: %s' % ', '.join(layers))
bl = [l for l in layers if 'buildings' in l][0]
b = gpd.read_file(gpkg, layer=bl, columns=['osm_id', 'type']).to_crs(3794)
b['area'] = b.geometry.area
b = b[b.area >= 10].reset_index(drop=True)                      # drop slivers < 10 m2
pt = b.geometry.representative_point()
b['x'], b['y'] = pt.x.values, pt.y.values
b = b.drop(columns='geometry')
b['res'] = ~b['type'].fillna('').str.lower().isin(NONRES)
note('buildings >= 10 m2: %d (residential-type %d); total footprint %.1f km2'
     % (len(b), b.res.sum(), b.area.sum() / 1e6))


def sample(path, xs, ys):
    with rasterio.open(path) as ds:
        a = ds.read(1); nd = ds.nodata
        r, c = rasterio.transform.rowcol(ds.transform, xs, ys)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
    v = np.full(len(xs), np.nan)
    v[ok] = a[r[ok], c[ok]]
    if nd is not None:
        v[v == nd] = np.nan
    return v


thr = pd.read_csv(THR).set_index('Model').CSI_threshold
b['inv'] = sample(REF, b.x.values, b.y.values)
b = b[b.inv.notna()].reset_index(drop=True)
probs = {}
for m in ['RF', 'XGBoost', 'CatBoost', 'DNN', 'Ensemble_mean']:
    probs[m] = sample(PROB % m, b.x.values, b.y.values)
b['p'] = probs['Ensemble_mean']
b['flag'] = b.p >= thr['Ensemble_mean']
b['flag_prev'] = b.p >= PREV_THR
b['agree'] = sum((probs[m] >= thr[m]).astype(int) for m in ['RF', 'XGBoost', 'CatBoost', 'DNN'])
b['cls'] = np.where(b.inv == 1, 'A', np.where(b.flag, 'B', 'C'))
note('buildings inside Slovenia grid: %d  (%.0f s)' % (len(b), time.time() - t0))

# ── population, dasymetric ───────────────────────────────────────────────────
cz = pd.read_parquet(CENSUS, columns=['GRD_ID', 'T', 'Y_LT15', 'Y_GE65', 'CNTR_ID'])
cz = cz[cz.CNTR_ID.fillna('').str.contains('SI') & (cz['T'] > 0)].copy()
for c in ['Y_LT15', 'Y_GE65']:
    cz.loc[cz[c] < 0, c] = np.nan
xy = cz.GRD_ID.str.extract(r'N(\d+)E(\d+)').astype(float)
cz['N'], cz['E'] = xy[0].values, xy[1].values
to3035 = Transformer.from_crs(3794, 3035, always_xy=True)
ex, ny = to3035.transform(b.x.values, b.y.values)
b['cell'] = (np.floor(ny / 1000) * 1000).astype(np.int64).astype(str) + '_' + \
            (np.floor(ex / 1000) * 1000).astype(np.int64).astype(str)
cz['cell'] = cz.N.astype(np.int64).astype(str) + '_' + cz.E.astype(np.int64).astype(str)
w = np.where(b.res, b.area, 0.0)
tot = pd.Series(w).groupby(b.cell.values).sum()
b['w'] = w / b.cell.map(tot).replace(0, np.nan).values
cz = cz.set_index('cell')
for c in ['T', 'Y_LT15', 'Y_GE65']:
    b['pop_' + c] = b.w * b.cell.map(cz[c]).values
b[['pop_T', 'pop_Y_LT15', 'pop_Y_GE65']] = b[['pop_T', 'pop_Y_LT15', 'pop_Y_GE65']].fillna(0)
alloc = b.pop_T.sum()
# cells with people but no residential-type building: keep at the cell centre
un = cz[~cz.index.isin(tot[tot > 0].index)].copy()
fr3035 = Transformer.from_crs(3035, 3794, always_xy=True)
ux, uy = fr3035.transform(un.E.values + 500, un.N.values + 500)
un['inv'] = sample(REF, ux, uy)
up = sample(PROB % 'Ensemble_mean', ux, uy)
un['cls'] = np.where(un.inv == 1, 'A', np.where(up >= thr['Ensemble_mean'], 'B', 'C'))
un = un[un.inv.notna()]
note('census population (SI cells): %d; allocated to buildings %d (%.1f %%); '
     'kept at cell centres %d' % (cz['T'].sum(), alloc, 100 * alloc / cz['T'].sum(), un['T'].sum()))


# ── summary by class ─────────────────────────────────────────────────────────
def summarise(cls_col, label):
    rows = []
    for k in ['A', 'B', 'C']:
        s = b[b[cls_col] == k]; u = un[un.cls == k] if cls_col == 'cls' else un.iloc[:0]
        pop = s.pop_T.sum() + u['T'].sum()
        rows.append(dict(variant=label, cls=k, buildings=len(s), res_buildings=int(s.res.sum()),
                         footprint_km2=s.area.sum() / 1e6, population=pop,
                         pop_lt15=s.pop_Y_LT15.sum() + u.Y_LT15.sum(),
                         pop_ge65=s.pop_Y_GE65.sum() + u.Y_GE65.sum()))
    return rows


b['cls_prev'] = np.where(b.inv == 1, 'A', np.where(b.flag_prev, 'B', 'C'))
b['cls_agree3'] = np.where(b.inv == 1, 'A', np.where(b.agree >= 3, 'B', 'C'))
S = pd.DataFrame(summarise('cls', 'screening (ensemble 0.57)') +
                 summarise('cls_prev', 'prevalence threshold (0.885)') +
                 summarise('cls_agree3', '>= 3 of 4 learners'))
S['share_ge65'] = S.pop_ge65 / S.population
S['share_lt15'] = S.pop_lt15 / S.population
tb = S.groupby('variant').buildings.transform('sum'); tp = S.groupby('variant').population.transform('sum')
S['buildings_pct'] = 100 * S.buildings / tb; S['population_pct'] = 100 * S.population / tp
S.round(4).to_csv(os.path.join(OUT, 'summary.csv'), index=False)
print(S.round(3).to_string(index=False))
nat65 = cz.Y_GE65.sum() / cz['T'].sum(); nat15 = cz.Y_LT15.sum() / cz['T'].sum()
note('national share 65+: %.4f, under 15: %.4f' % (nat65, nat15))

# ── independent check: report rates per 1 000 buildings ──────────────────────
s = pd.read_parquet(SITES)
s['cls'] = np.where(s.inv == 1, 'A', np.where(s.flagged, 'B', 'C'))
nb = b.groupby('cls').size()
R = []
for name, sel in [('river-flood, all', s.hazard == 'riverine'),
                  ('river-flood, Aug 2023', (s.hazard == 'riverine') & s.aug23),
                  ('pluvial', s.hazard == 'pluvial'),
                  ('wind/snow/ice (comparison)', s.hazard == 'control')]:
    c = s[sel].groupby('cls').size()
    for k in ['A', 'B', 'C']:
        R.append(dict(reports=name, cls=k, n_sites=int(c.get(k, 0)), buildings=int(nb[k]),
                      per_1000_buildings=1000 * c.get(k, 0) / nb[k]))
R = pd.DataFrame(R)
piv = R.pivot(index='reports', columns='cls', values='per_1000_buildings')
piv['B_over_C'] = piv.B / piv.C; piv['A_over_C'] = piv.A / piv.C
R.round(3).to_csv(os.path.join(OUT, 'report_rates.csv'), index=False)
piv.round(3).to_csv(os.path.join(OUT, 'report_rate_ratios.csv'))
print(piv.round(2).to_string())
rf = piv.loc['river-flood, all']; ct = piv.loc['wind/snow/ice (comparison)']
note('river-flood reports per 1000 buildings: A %.1f, B %.1f, C %.1f; comparison A %.1f, B %.1f, C %.1f;'
     ' B/C ratio %.2f (comparison %.2f)'
     % (rf.A, rf.B, rf.C, ct.A, ct.B, ct.C, rf.B_over_C, ct.B_over_C))

# ── facilities ───────────────────────────────────────────────────────────────
FAC = {'hospital': 'hospital', 'clinic': 'clinic', 'doctors': 'clinic', 'school': 'school',
       'kindergarten': 'kindergarten', 'nursing_home': 'care home', 'fire_station': 'fire station',
       'police': 'police'}
fl = []
for l in [l for l in layers if 'pois' in l]:
    g = gpd.read_file(gpkg, layer=l, columns=['fclass']).to_crs(3794)
    g = g[g.fclass.isin(FAC)]
    p = g.geometry.representative_point()
    fl.append(pd.DataFrame({'kind': g.fclass.map(FAC).values, 'x': p.x.values, 'y': p.y.values}))
F = pd.concat(fl, ignore_index=True)
F['inv'] = sample(REF, F.x.values, F.y.values)
F['p'] = sample(PROB % 'Ensemble_mean', F.x.values, F.y.values)
F = F[F.inv.notna()]
F['cls'] = np.where(F.inv == 1, 'A', np.where(F.p >= thr['Ensemble_mean'], 'B', 'C'))
FT = F.groupby(['kind', 'cls']).size().unstack(fill_value=0)
FT.to_csv(os.path.join(OUT, 'facilities.csv'))
print(FT.to_string())

# ── by warning unit ──────────────────────────────────────────────────────────
units = gpd.read_file(UNITS).to_crs(3794)[['ime', 'geometry']]
pts = gpd.GeoDataFrame(b[['cls', 'pop_T', 'pop_Y_GE65']], crs=3794,
                       geometry=gpd.points_from_xy(b.x, b.y))
j = gpd.sjoin(pts, units, predicate='within')
U = j.groupby(['ime', 'cls']).agg(buildings=('cls', 'size'), population=('pop_T', 'sum'),
                                   pop_ge65=('pop_Y_GE65', 'sum')).unstack(fill_value=0)
U.columns = ['%s_%s' % c for c in U.columns]
U['B_over_A_buildings'] = U.buildings_B / U.buildings_A.replace(0, np.nan)
U.round(2).to_csv(os.path.join(OUT, 'by_unit.csv'))
open(os.path.join(OUT, 'notes.txt'), 'w').write('\n'.join(notes) + '\n')
note('done (%.0f s)' % (time.time() - t0))
