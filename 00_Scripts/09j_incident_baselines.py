"""
09j — Independent incident validation, v2 (review 2026-10-09): baselines, confidence intervals, robustness.
==========================================================================================================
Same sites as 09i (river-flood sites outside the inventory vs wind/snow/ice sites outside it that were never
flood-reported; placeholder coordinates reused >= 20 times removed). Until 2026-12-23 the comparison class also held the
1,590 sites inside the inventory, which made the comparison uneven. Adds what a referee will ask:
  * bootstrap 95 % CIs (2000 resamples of 10 km blocks, flood and comparison sites together) for every model's AUC, and for the
    ensemble's gain over HAND. Until 2026-12-24 single sites were resampled; reports cluster in space, so those intervals were too narrow;
  * terrain baselines on the same sites: HAND, distance to river, elevation (no fitting), and a 5-fold
    cross-validated logistic model on their ranks (fitted on the test sites, so favourable to the baseline);
  * the 50 m tolerance applied to the comparison sites too (09i applied it to flood sites only);
  * AUC within elevation quintiles, and with comparison sites reweighted to the flood sites' elevation;
  * AUC against each comparison group (wind, snow, ice);
  * shares flagged at the screening and the prevalence threshold, and between them, with bootstrap CIs of the ratio;
  * the same test for sites farther than 50, 100 and 200 m from the inventory, and by hydrological regime (08f).
Needs openpyxl (set PYTHONPATH to a directory that has it if the env lacks it).
Outputs → 09_Analysis/incident_baselines[_<set>]/: auc_ci.csv, baselines.csv, elevation_bands.csv, tolerance50m.csv, notes.txt;
for the adopted maps also thresholds.csv, distance.csv, regimes.csv, within_block.csv (AUC and gain from pairs inside the same block)
"""
import os, numpy as np, pandas as pd, rasterio, geopandas as gpd
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from pyproj import Transformer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = os.environ.get('MAP_SIZE', '10x')
MAPSET = os.environ.get('MAP_SET')                 # None = the 10x maps; else a 06v2_predict run folder, e.g. 10x_prev
F = os.path.join(ROOT, '01_Input_Features')
PM = os.path.join(ROOT, '06_Probability_Maps', MAPSET) if MAPSET else os.path.join(ROOT, '06_Probability_Maps', SIZE)
CM = os.path.join(ROOT, '07_Classified_Maps', MAPSET) if MAPSET else os.path.join(ROOT, '07_Classified_Maps', SIZE)
OUT = os.path.join(ROOT, '09_Analysis', 'incident_baselines' + ('_' + MAPSET.replace('10x_', '') if MAPSET and MAPSET != '10x' else '')); os.makedirs(OUT, exist_ok=True)
MODELS = ['XGBoost', 'Ensemble_mean', 'CatBoost', 'RF', 'DNN']
RIV, CONTROL, TOL, B, SEED = 'poplave ob vodotokih', ['Močan veter', 'Visok sneg', 'Žled'], 4, 2000, 42
notes = []
def note(s): print(s, flush=True); notes.append(s)

ev = pd.read_excel(os.path.join(ROOT, '00_External_Data', 'Events_natural-disasters_2005-2026_all-atts.xlsx'),
                   usecols=['NastanekDatumCas', 'WGSLat', 'WGSLon', 'SkupinaDogodka', 'Dogodek']).dropna(subset=['WGSLat', 'WGSLon'])
ev['key'] = ev.WGSLat.round(5).astype(str) + ',' + ev.WGSLon.round(5).astype(str)
fl = ev[ev.Dogodek.isin([RIV, 'poplave meteorne vode', 'poplave zaradi dviga podtalnice, kanalizacijskih vod'])].copy()
fl = fl[fl.key.map(fl.key.value_counts()) < 20]
fl['aug23'] = fl.NastanekDatumCas.between('2023-08-03', '2023-08-20', inclusive='left')
s = fl[fl.Dogodek == RIV].groupby('key').agg(lat=('WGSLat', 'first'), lon=('WGSLon', 'first'), aug23=('aug23', 'any')).reset_index()
ct = ev[ev.SkupinaDogodka.isin(CONTROL)]; ct = ct[ct.key.map(ct.key.value_counts()) < 20].drop_duplicates('key')
ct = ct[~ct.key.isin(set(ev.loc[ev.SkupinaDogodka == 'Poplave', 'key']))]
tr = Transformer.from_crs(4326, 3794, always_xy=True)
sx, sy = tr.transform(s.lon.values, s.lat.values); cx, cy = tr.transform(ct.WGSLon.values, ct.WGSLat.values)


@lru_cache(maxsize=None)
def raster(path):
    with rasterio.open(path) as d:
        return d.read(1), d.nodata, d.transform


def sample(path, xs, ys, k=0):
    """Value at the cell (k = 0) or max over a (2k+1)² window (k = TOL: 50 m tolerance)."""
    a, nd, tf = raster(path)
    r, c = rasterio.transform.rowcol(tf, xs, ys); r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1]); v = np.full(len(r), np.nan)
    for i in np.flatnonzero(ok):
        w = a[max(r[i] - k, 0):r[i] + k + 1, max(c[i] - k, 0):c[i] + k + 1].astype('float64')
        if nd is not None: w[w == nd] = np.nan
        v[i] = np.nanmax(w) if np.isfinite(w).any() else np.nan
    return v


lay = {'inv': os.path.join(ROOT, '01_Input_Features', 'Flooded_NoFlood.tif'), 'elev': os.path.join(F, 'elevation.tif'),
       'hand': os.path.join(F, 'hand.tif'), 'd2r': os.path.join(F, 'Distance_to_River.tif')}
lay.update({f'p_{m}': os.path.join(PM, f'FSM_{m}_probability.tif') for m in MODELS})
with ThreadPoolExecutor(5) as ex:                                       # read every raster once
    list(ex.map(raster, [*lay.values(), *(os.path.join(CM, f'FSM_{m}_binary.tif') for m in MODELS)]))
S = pd.DataFrame({k: sample(v, np.asarray(sx), np.asarray(sy)) for k, v in lay.items()}); S['aug23'] = s.aug23.values; S['y'] = 1
C = pd.DataFrame({k: sample(v, np.asarray(cx), np.asarray(cy)) for k, v in lay.items()}); C['aug23'] = False; C['y'] = 0
C['grp'] = ct.SkupinaDogodka.values
S['x'], S['y_m'], C['x'], C['y_m'] = sx, sy, cx, cy
n_in = int(((C.inv == 1) & C.p_Ensemble_mean.notna()).sum())
S = S[(S.inv == 0) & S.p_Ensemble_mean.notna()]; C = C[(C.inv == 0) & C.p_Ensemble_mean.notna()]
S_idx, C_idx = S.index.values, C.index.values
for m in MODELS:
    b = os.path.join(CM, f'FSM_{m}_binary.tif')
    S[f'b_{m}'] = sample(b, np.asarray(sx), np.asarray(sy))[S_idx]; C[f'b_{m}'] = sample(b, np.asarray(cx), np.asarray(cy))[C_idx]
    S[f'b50_{m}'] = sample(b, np.asarray(sx), np.asarray(sy), TOL)[S_idx]; C[f'b50_{m}'] = sample(b, np.asarray(cx), np.asarray(cy), TOL)[C_idx]
D = pd.concat([S, C], ignore_index=True)
note(f'flood sites outside inventory {len(S)}, of which Aug 2023 {int(S.aug23.sum())}; comparison sites outside inventory {len(C)} ({n_in} inside left out)')

rng = np.random.default_rng(SEED)
i1, i0 = np.flatnonzero(D.y.values == 1), np.flatnonzero(D.y.values == 0)
def auc_codes(cp, cn, K):
    """AUC from the score ranks (ties share a code) of positives and negatives."""
    hp, hn = np.bincount(cp, minlength=K), np.bincount(cn, minlength=K)
    return (hp * (np.cumsum(hn) - 0.5 * hn)).sum() / (cp.size * cn.size)
BLOCK = 10000.0                                                        # m
def blocks(q): return pd.factorize((q.x // BLOCK).astype(int).astype(str) + '_' + (q.y_m // BLOCK).astype(int).astype(str))[0]
def wauc(code, y, w, K):
    """AUC from the score ranks with site weights w (ties share a code)."""
    hp, hn = np.bincount(code, w * (y == 1), K), np.bincount(code, w * (y == 0), K)
    return (hp * (np.cumsum(hn) - 0.5 * hn)).sum() / (hp.sum() * hn.sum())
def draws(b, n=B):
    """Weights of the sites when whole blocks are drawn with replacement."""
    k = b.max() + 1
    for _ in range(n): yield np.bincount(rng.integers(0, k, k), minlength=k)[b].astype(float)
def pct(v): v = np.asarray(v); return np.percentile(v[np.isfinite(v)], [2.5, 97.5])
def boot_ci(score, sub=None):
    k = np.r_[i1, i0] if sub is None else np.r_[np.intersect1d(i1, sub), i0]
    y, code, b = D.y.values[k], np.unique(score[k], return_inverse=True)[1], pd.factorize(blocks(D)[k])[0]; K = code.max() + 1
    return pct([wauc(code, y, w, K) for w in draws(b)])
def gain_ci(y, a, b, blk):
    """AUC(a) - AUC(b) on the same sites with a paired block-bootstrap 95 % CI."""
    ca, cb = (np.unique(q, return_inverse=True)[1] for q in (a, b)); ka, kb = ca.max() + 1, cb.max() + 1; blk = pd.factorize(blk)[0]; o = np.ones(len(y))
    with np.errstate(invalid='ignore', divide='ignore'):
        v = [wauc(ca, y, w, ka) - wauc(cb, y, w, kb) for w in draws(blk)]
    return wauc(ca, y, o, ka) - wauc(cb, y, o, kb), *pct(v)
rows = []
aug = np.flatnonzero(D.aug23.values)
for m in MODELS:
    p = D[f'p_{m}'].values
    lo, hi = boot_ci(p); la, ha = boot_ci(p, aug)
    sub = np.r_[np.intersect1d(i1, aug), i0]; oth = np.r_[np.setdiff1d(i1, aug), i0]
    rows.append(dict(model=m, AUC=roc_auc_score(D.y, p), CI_lo=lo, CI_hi=hi,
                     AUC_aug2023=roc_auc_score(D.y.values[sub], p[sub]), CI_lo_aug=la, CI_hi_aug=ha,
                     AUC_other_dates=roc_auc_score(D.y.values[oth], p[oth])))
pd.DataFrame(rows).round(6).to_csv(os.path.join(OUT, 'auc_ci.csv'), index=False)
note(pd.DataFrame(rows).round(3).to_string(index=False))

# terrain baselines
d = D.dropna(subset=['hand', 'd2r', 'elev']).copy()
base = [dict(predictor='ensemble map', AUC=roc_auc_score(d.y, d.p_Ensemble_mean)),
        dict(predictor='distance to river (−)', AUC=roc_auc_score(d.y, -d.d2r)),
        dict(predictor='HAND (−)', AUC=roc_auc_score(d.y, -d.hand)),
        dict(predictor='elevation (−)', AUC=roc_auc_score(d.y, -d.elev))]
for name, cols in (('HAND + distance to river + elevation, 5-fold logistic on the test sites', ['hand', 'd2r', 'elev']),
                   ('ensemble + the three terrain variables, 5-fold logistic', ['p_Ensemble_mean', 'hand', 'd2r', 'elev'])):
    pr = cross_val_predict(LogisticRegression(max_iter=1000), d[cols].rank(pct=True).values, d.y, cv=5, method='predict_proba')[:, 1]
    base.append(dict(predictor=name, AUC=roc_auc_score(d.y, pr)))
pd.DataFrame(base).round(6).to_csv(os.path.join(OUT, 'baselines.csv'), index=False)
note(pd.DataFrame(base).round(3).to_string(index=False))

# gain of the ensemble over HAND, paired bootstrap on the same sites
note('AUC gain of the ensemble over HAND: %.4f (95 %% CI %.4f-%.4f)' % gain_ci(d.y.values, d.p_Ensemble_mean.values, -d.hand.values, blocks(d)))

# elevation robustness
D['eq'] = pd.qcut(D.elev, 5, labels=False)
eb = [dict(band=int(b), elev_min=g.elev.min(), elev_max=g.elev.max(), n_flood=int(g.y.sum()), n_comp=int((g.y == 0).sum()),
           AUC_ensemble=roc_auc_score(g.y, g.p_Ensemble_mean), AUC_HAND=roc_auc_score(g.dropna(subset=['hand']).y, -g.dropna(subset=['hand']).hand))
      for b, g in D.groupby('eq')]
bins = np.quantile(D.elev, np.linspace(0, 1, 21)); D['b20'] = np.clip(np.digitize(D.elev, bins[1:-1]), 0, 19)
pf, pc = D[D.y == 1].b20.value_counts(normalize=True), D[D.y == 0].b20.value_counts(normalize=True)
w = np.where(D.y == 1, 1.0, D.b20.map(pf / pc).fillna(0).values)
eb.append(dict(band='elevation-matched (comparison reweighted)', AUC_ensemble=roc_auc_score(D.y, D.p_Ensemble_mean, sample_weight=w)))
for g in CONTROL:
    dd = D[(D.y == 1) | (D.grp == g)]; eb.append(dict(band=f'vs {g} only', n_comp=int((dd.y == 0).sum()), AUC_ensemble=roc_auc_score(dd.y, dd.p_Ensemble_mean)))
pd.DataFrame(eb).round(6).to_csv(os.path.join(OUT, 'elevation_bands.csv'), index=False)
note(pd.DataFrame(eb).round(3).to_string(index=False))
note(f'median elevation: flood {S.elev.median():.0f} m, comparison {C.elev.median():.0f} m')

# 50 m tolerance for both classes
tol = [dict(model=m, flagged_flood=S[f'b_{m}'].mean(), flagged_comp=C[f'b_{m}'].mean(), ratio=S[f'b_{m}'].mean() / C[f'b_{m}'].mean(),
            flagged50_flood=S[f'b50_{m}'].mean(), flagged50_comp=C[f'b50_{m}'].mean(), ratio50=S[f'b50_{m}'].mean() / C[f'b50_{m}'].mean())
       for m in MODELS]
pd.DataFrame(tol).round(6).to_csv(os.path.join(OUT, 'tolerance50m.csv'), index=False)
note(pd.DataFrame(tol).round(3).to_string(index=False))
if not MAPSET or MAPSET == '10x':
    T1, T2 = 0.57, 0.885                              # ensemble screening and prevalence thresholds
    pS, pC = S.p_Ensemble_mean.values, C.p_Ensemble_mean.values
    bS, bC = np.split(blocks(pd.concat([S[['x', 'y_m']], C[['x', 'y_m']]])), [len(S)]); S['blk'], C['blk'] = bS, bC
    def ratio(a, b, ba=None, bb=None):
        """Shares of flood and comparison sites with condition a, b (blocks ba, bb); their ratio and block-bootstrap CI."""
        ba, bb = bS if ba is None else ba, bC if bb is None else bb; k = pd.factorize(np.r_[ba, bb])[0]; ka, kb = k[:a.size], k[a.size:]; v = []
        with np.errstate(invalid='ignore', divide='ignore'):
            for w in draws(k): wa, wb = w[:a.size], w[a.size:]; v.append((wa * a).sum() / wa.sum() / ((wb * b).sum() / wb.sum()))
        lo, hi = pct(v); return dict(n_flood=a.size, n_comp=b.size, flood=a.mean(), comp=b.mean(), ratio=a.mean() / b.mean(), CI_lo=lo, CI_hi=hi)
    au = S.aug23.values.astype(bool)
    all_sites = ratio(pS >= T1, pC >= T1)
    tab = [dict(sites='all dates', condition='screening threshold (0.57)', **all_sites),
           dict(sites='all dates', condition='prevalence threshold (0.885)', **ratio(pS >= T2, pC >= T2)),
           dict(sites='all dates', condition='between the two', **ratio((pS >= T1) & (pS < T2), (pC >= T1) & (pC < T2))),
           dict(sites='August 2023', condition='screening threshold (0.57)', **ratio(pS[au] >= T1, pC >= T1, bS[au])),
           dict(sites='August 2023', condition='prevalence threshold (0.885)', **ratio(pS[au] >= T2, pC >= T2, bS[au]))]
    pd.DataFrame(tab).round(6).to_csv(os.path.join(OUT, 'thresholds.csv'), index=False)
    note(pd.DataFrame(tab).round(3).to_string(index=False))

    # distance from the inventory
    inv, _, tf = raster(lay['inv'])
    fr, fc = np.nonzero(inv == 1); tree = cKDTree(np.c_[fr, fc])           # nearest inventory cell, centre to centre
    for q in (S, C):
        rr, cc = rasterio.transform.rowcol(tf, q.x.values, q.y_m.values); q['dist'] = tree.query(np.c_[rr, cc], workers=8)[0] * abs(tf.a)
    del tree
    tab = []
    for lo in (0, 50, 100, 200, 500):
        a, b = S[S.dist > lo], C[C.dist > lo]; l = np.r_[np.ones(len(a)), np.zeros(len(b))]
        tab.append(dict(beyond_m=lo, share_of_flood_sites=len(a) / len(S), **(all_sites if lo == 0 else ratio(a.p_Ensemble_mean.values >= T1, b.p_Ensemble_mean.values >= T1, a.blk.values, b.blk.values)),
                        AUC=roc_auc_score(l, np.r_[a.p_Ensemble_mean, b.p_Ensemble_mean]), AUC_HAND=roc_auc_score(l, -np.r_[a.hand, b.hand])))
    pd.DataFrame(tab).round(6).to_csv(os.path.join(OUT, 'distance.csv'), index=False)
    note(pd.DataFrame(tab).round(3).to_string(index=False))

    # hydrological regimes, grouped as in 08f_transfer_tests.py
    REGIMES = {
        'Alpine': ['Zgornja Soča', 'Srednja Soča', 'Idrijca', 'Zgornja Sava', 'Sora', 'Kamniška Bistrica', 'Savinja', 'Zgornja Drava'],
        'Dinaric karst': ['Kras', 'Reka', 'Kraška Ljubljanica', 'Krka', 'Kolpa'],
        'sub-Pannonian': ['Mura', 'Ledava in Velika Krka', 'Pesnica in Ščavnica', 'Dravinja', 'Spodnja Drava', 'Sotla', 'Spodnja Sava'],
        'sub-Mediterranean': ['Morje', 'Vipava', 'Rižana in Dragonja'],
        'central basins': ['Ljubljanica', 'Gradaščica', 'Srednja Sava']}
    u = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'geo_static.json')).to_crs(3794)
    u['regime'] = u.ime.map({n: g for g, ns in REGIMES.items() for n in ns}); assert u.regime.notna().all()
    reg = lambda q: gpd.sjoin(gpd.GeoDataFrame(q[['x']], geometry=gpd.points_from_xy(q.x, q.y_m), crs=3794), u[['regime', 'geometry']],
                              predicate='within').regime.groupby(level=0).first().reindex(q.index)
    S['regime'], C['regime'] = reg(S), reg(C); tab = []
    note(f'sites outside every warning unit: flood {S.regime.isna().sum()}, comparison {C.regime.isna().sum()}')
    for g in REGIMES:
        a, b = S[S.regime == g], C[C.regime == g]; l = np.r_[np.ones(len(a)), np.zeros(len(b))]
        e_, h_ = np.r_[a.p_Ensemble_mean, b.p_Ensemble_mean], -np.r_[a.hand, b.hand]; gn = gain_ci(l, e_, h_, np.r_[a.blk.values, b.blk.values])
        tab.append(dict(regime=g, **ratio(a.p_Ensemble_mean.values >= T1, b.p_Ensemble_mean.values >= T1, a.blk.values, b.blk.values),
                        AUC=roc_auc_score(l, e_), AUC_HAND=roc_auc_score(l, h_), gain=gn[0], gain_lo=gn[1], gain_hi=gn[2],
                        flood_aug2023=a.aug23.mean()))
    pd.DataFrame(tab).round(6).to_csv(os.path.join(OUT, 'regimes.csv'), index=False)
    note(pd.DataFrame(tab).round(3).to_string(index=False))
    # flood and comparison sites of the same 10 km block only: removes the difference between regions (August 2023 hit one part of the country)
    G = pd.concat([S.assign(y=1), C.assign(y=0)]).dropna(subset=['hand']); tab = []
    for name, q in [('all', G)] + [(g, G[G.regime == g]) for g in REGIMES]:
        o = np.array([((k.y == 1).sum(), (k.y == 1).sum() * (k.y == 0).sum(), roc_auc_score(k.y, k.p_Ensemble_mean), roc_auc_score(k.y, -k.hand)) for _, k in q.groupby('blk') if k.y.nunique() == 2])
        for wn, wi in (('pairs', 1), ('flood sites', 0)):
            f = lambda i: (np.average(o[i, 2], weights=o[i, wi]), np.average(o[i, 3], weights=o[i, wi])); m, h = f(np.arange(len(o))); v = np.array([f(rng.integers(0, len(o), len(o))) for _ in range(B)]); lo, hi = pct(v[:, 0] - v[:, 1])
            tab.append(dict(sites=name, blocks=len(o), weight=wn, AUC=m, AUC_HAND=h, gain=m - h, gain_lo=lo, gain_hi=hi))
    pd.DataFrame(tab).round(6).to_csv(os.path.join(OUT, 'within_block.csv'), index=False); note(pd.DataFrame(tab).round(3).to_string(index=False))
open(os.path.join(OUT, 'notes.txt'), 'w').write('\n'.join(notes) + '\n')
