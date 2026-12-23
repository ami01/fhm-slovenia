#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10n -- Figures added for the Natural Hazards version (2026-12-02).

    reports      main   Where the independent river-flood reports fall (national 5 km grid
                        and a zoom on the area hit hardest in August 2023)
    robustness   main   One matrix of every robustness test against its reference
    fr           supp   Frequency-ratio curves of the leading continuous factors (model-free)
    catchments   supp   POD, FAR and CSI of the delivered ensemble map in 225 catchments

Report coordinates are exact intervention sites (released by the Administration for Civil
Protection on request only), so both report panels aggregate them before display: 5 km
cells nationally and 250 m cells in the zoom.

    python3 00_Scripts/10n_nh_figures.py [reports robustness fr catchments]
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import ListedColormap, TwoSlopeNorm, Normalize
import rasterio
from rasterio.windows import from_bounds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _figstyle as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, '09_Analysis')
FEAT = os.path.join(ROOT, '01_Input_Features')
REF = os.path.join(FEAT, 'Flooded_NoFlood.tif')
BIN = os.path.join(ROOT, '07_Classified_Maps', '10x', 'FSM_Ensemble_mean_binary.tif')
SITES = os.path.join(ROOT, '00_External_Data', 'exposure', 'report_sites.parquet')
OUT_M = os.path.join(ROOT, 'Manuscript', 'NH', 'figures', 'main')
OUT_S = os.path.join(ROOT, 'Manuscript', 'NH', 'figures', 'supplementary')
FIG_W = S.FIG_W
plt.rcParams.update(S.RCPARAMS)
INV_C, FLAG_C, HIT_C, MISS_C = '#4a7fb5', '#f0a04b', '#c0392b', '#7f8c8d'


def save(fig, path):
    fig.savefig(path, dpi=S.DPI, facecolor='white', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('wrote', os.path.relpath(path, ROOT))


def national_mask(dec=40):
    with rasterio.open(REF) as ds:
        h, w = ds.height // dec, ds.width // dec
        a = ds.read(1, out_shape=(h, w), resampling=rasterio.enums.Resampling.nearest)
        b = ds.bounds
        nd = ds.nodata
    return (a != nd), [b.left, b.left + w * dec * 12.5, b.top - h * dec * 12.5, b.top]


# ─────────────────────────────────────────────────────────────────────────────
def reports():
    s = pd.read_parquet(SITES)
    r = s[(s.hazard == 'riverine') & (s.inv == 0)].copy()
    land, ext = national_mask()

    # national: 5 km cells
    G = 5000.0
    r['gx'] = np.floor(r.x / G) * G + G / 2; r['gy'] = np.floor(r.y / G) * G + G / 2
    g = r.groupby(['gx', 'gy']).agg(n=('flagged', 'size'), f=('flagged', 'mean'),
                                    a=('aug23', 'mean')).reset_index()

    # zoom window: the 30 km square with most August 2023 reports outside the inventory
    W = 30000.0
    ra = r[r.aug23]
    best, bx, by = -1, 0, 0
    for cx in np.arange(ra.x.min(), ra.x.max(), 2500):
        for cy in np.arange(ra.y.min(), ra.y.max(), 2500):
            k = ((ra.x >= cx) & (ra.x < cx + W) & (ra.y >= cy) & (ra.y < cy + W)).sum()
            if k > best:
                best, bx, by = k, cx, cy
    zb = (bx, by, bx + W, by + W)
    with rasterio.open(REF) as ds:
        win = from_bounds(*zb, ds.transform); inv = ds.read(1, window=win)
    with rasterio.open(BIN) as ds:
        win = from_bounds(*zb, ds.transform); b = ds.read(1, window=win)
    z = np.zeros(inv.shape, np.uint8)
    z[(b == 1) & (inv == 0)] = 2
    z[inv == 1] = 1
    zr = r[(r.x >= zb[0]) & (r.x < zb[2]) & (r.y >= zb[1]) & (r.y < zb[3])].copy()
    C = 250.0
    zr['cx'] = np.floor(zr.x / C) * C + C / 2; zr['cy'] = np.floor(zr.y / C) * C + C / 2
    zc = zr.groupby(['cx', 'cy']).agg(n=('flagged', 'size'), f=('flagged', 'mean')).reset_index()

    fig = plt.figure(figsize=(FIG_W, 3.15))
    ax = fig.add_axes([0.0, 0.10, 0.56, 0.86])
    ax.imshow(np.where(land, 1, np.nan), extent=ext, cmap=ListedColormap(['#ececec']),
              interpolation='nearest')
    sc = ax.scatter(g.gx, g.gy, s=2.2 + 5.5 * np.sqrt(g.n), c=100 * g.f, cmap='RdYlBu_r',
                    vmin=0, vmax=100, edgecolor='#333333', linewidth=0.2, zorder=3)
    ax.add_patch(mpatches.Rectangle((zb[0], zb[1]), W, W, fill=False, ec='k', lw=0.8, zorder=4))
    ax.text(zb[2] + 2000, zb[3], '(b)', fontsize=6.5, va='top')
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.axis('off')
    S.panel(ax, 'a', 'Reports outside the inventory (5 km cells)')
    cax = fig.add_axes([0.05, 0.08, 0.22, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
    cb.set_label('share on flagged terrain (%)', fontsize=6.3); cb.ax.tick_params(labelsize=6)
    for k, nn in enumerate([1, 10, 50]):
        ax.scatter([], [], s=2.2 + 5.5 * np.sqrt(nn), facecolor='none', edgecolor='#333333',
                   lw=0.4, label='%d' % nn)
    ax.legend(title='reports per cell', loc='lower right', bbox_to_anchor=(1.0, -0.13),
              ncol=3, fontsize=6, title_fontsize=6.3, frameon=False, handletextpad=0.2,
              columnspacing=0.8)

    ax2 = fig.add_axes([0.58, 0.10, 0.42, 0.86])
    cm = ListedColormap(['white', INV_C, FLAG_C])
    ax2.imshow(z, extent=[zb[0], zb[2], zb[1], zb[3]], cmap=cm, vmin=0, vmax=2,
               interpolation='nearest')
    hit = zc.f >= 0.5
    ax2.scatter(zc.cx[hit], zc.cy[hit], s=3 + 2.5 * zc.n[hit], color=HIT_C, edgecolor='k',
                lw=0.2, zorder=3)
    ax2.scatter(zc.cx[~hit], zc.cy[~hit], s=3 + 2.5 * zc.n[~hit], facecolor='white',
                edgecolor='k', lw=0.4, zorder=3)
    ax2.set_xlim(zb[0], zb[2]); ax2.set_ylim(zb[1], zb[3]); ax2.set_aspect('equal')
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.plot([zb[2] - 9000, zb[2] - 4000], [zb[1] + 1500] * 2, color='k', lw=1.4)
    ax2.text(zb[2] - 6500, zb[1] + 2100, '5 km', ha='center', fontsize=6)
    S.panel(ax2, 'b', 'Hardest-hit area, August 2023')
    hs = [mpatches.Patch(color=INV_C, label='flood inventory'),
          mpatches.Patch(color=FLAG_C, label='flagged, outside inventory'),
          mlines.Line2D([], [], ls='', marker='o', color=HIT_C, mec='k', mew=0.2, ms=4,
                        label='reports, mostly on flagged cells'),
          mlines.Line2D([], [], ls='', marker='o', mfc='white', mec='k', mew=0.4, ms=4,
                        label='reports, mostly not flagged')]
    ax2.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2,
               fontsize=5.8, frameon=False, handlelength=1.0, columnspacing=0.8)
    save(fig, os.path.join(OUT_M, 'Fig_reports_map.png'))
    zz = r[(r.x >= zb[0]) & (r.x < zb[2]) & (r.y >= zb[1]) & (r.y < zb[3])]
    print('zoom window', [round(v) for v in zb], 'reports outside inventory: %d (Aug 2023 %d),'
          ' flagged %.3f; national 5 km cells with reports: %d'
          % (len(zz), zz.aug23.sum(), zz.flagged.mean(), len(g)))
    with open(os.path.join(A, 'incident_reports', 'zoom_window.txt'), 'w') as f:
        f.write('zoom window D96/TM (xmin, ymin, xmax, ymax): %s\n' % [round(v) for v in zb])
        f.write('river-flood reports outside inventory in window: %d (Aug 2023: %d), '
                'flagged share %.3f\n' % (len(zz), zz.aug23.sum(), zz.flagged.mean()))


# ─────────────────────────────────────────────────────────────────────────────
def robustness():
    nan = np.nan
    # (label, inventory AUC, inventory CSI, reports flagged %, report AUC); first row of a
    # group is its reference.  Sources: Tables 3, 5-7 and Online Resource tables (shift,
    # operating, resolution); 09_Analysis/incident_baselines*/; 09_Analysis/resolution/.
    groups = [
        ('Transfer to withheld terrain\n(ensemble, national threshold)', [
            ('50 km blocks (reference)', 0.969, 0.776, nan, nan),
            ('+ 5 km buffer', 0.966, 0.721, nan, nan),
            ('whole regime withheld', 0.965, 0.767, nan, nan),
            ('block grid shifted 25 km', 0.975, 0.843, nan, nan)]),
        ('Delivered ensemble map\n(true base rate)', [
            ('12.5 m, screening threshold (reference)', 0.9930, 0.536, 42.3, 0.732),
            ('aggregated to 25 m', 0.9931, 0.537, 41.8, 0.732),
            ('aggregated to 50 m', 0.9927, 0.539, 40.8, 0.728),
            ('aggregated to 100 m', 0.9914, 0.539, 36.9, 0.720),
            ('prevalence threshold (0.885)', nan, 0.687, 8.9, 0.732),
            ('low-terrain non-flood sampling', nan, 0.678, 12.7, 0.731)]),
        ('Independent reports\n(ensemble AUC)', [
            ('all dates, 5 019 sites (reference)', nan, nan, nan, 0.732),
            ('August 2023 only', nan, nan, nan, 0.765),
            ('other dates only', nan, nan, nan, 0.680),
            ('comparison matched by elevation', nan, nan, nan, 0.749),
            ('wind sites only', nan, nan, nan, 0.727),
            ('snow sites only', nan, nan, nan, 0.748),
            ('ice sites only', nan, nan, nan, 0.822),
            ('HAND alone, no model', nan, nan, nan, 0.688)])]
    cols = ['Inventory\n$AUC$', 'Inventory\n$CSI$', 'Reports\nflagged (%)', 'Report\n$AUC$']
    fmt = ['%.3f', '%.3f', '%.1f', '%.3f']
    scale = [0.01, 0.1, 30.0, 0.06]                       # colour range of the change per column
    items = []                                   # ('group', name) or ('row', label, v, d)
    for gname, rr in groups:
        items.append(('group', gname.replace('\n', ' ')))
        ref = rr[0]
        for lab, *v in rr:
            d = [a - b if np.isfinite(a) and np.isfinite(b) else nan for a, b in zip(v, ref[1:])]
            items.append(('row', lab, v, d))
    n = len(items)
    CW, X0 = 1.15, 0.0                           # column width; first value column at X0
    fig, ax = plt.subplots(figsize=(FIG_W, 0.205 * n + 0.55))
    cmap = plt.get_cmap('RdBu')
    for i, it in enumerate(items):
        if it[0] == 'group':
            ax.text(-3.55, i + 0.62, it[1], ha='left', va='center', fontsize=6.4, fontweight='bold')
            ax.plot([-3.55, X0 + 4 * CW], [i + 0.98, i + 0.98], color='k', lw=0.5)
            continue
        _, lab, v, d = it
        isref = 'reference' in lab
        ax.text(-0.08, i + 0.5, lab.replace(' (reference)', ''), ha='right', va='center',
                fontsize=6.2, style='italic' if isref else 'normal')
        for j in range(4):
            x = X0 + j * CW
            if not np.isfinite(v[j]):
                ax.add_patch(mpatches.Rectangle((x, i), CW, 1, color='#f4f4f4', lw=0)); continue
            dd = d[j] if np.isfinite(d[j]) else 0.0
            c = '#ffffff' if isref else cmap(0.5 + 0.5 * np.clip(dd / scale[j], -1, 1))
            ax.add_patch(mpatches.Rectangle((x, i), CW, 1, color=c, lw=0))
            txt = fmt[j] % v[j]
            if not isref and np.isfinite(d[j]):
                txt += (' (%+.1f)' if j == 2 else ' (%+.3f)') % d[j]
            if isref:
                txt += ' ref.'
            ax.text(x + CW / 2, i + 0.5, txt, ha='center', va='center', fontsize=5.3,
                    color='k' if abs(dd / scale[j]) < 0.6 else 'white')
    for j, c in enumerate(cols):
        ax.text(X0 + j * CW + CW / 2, -0.15, c, ha='center', va='bottom', fontsize=6.4)
    for j in range(5):
        ax.plot([X0 + j * CW] * 2, [0, n], color='white', lw=1.2)
    ax.set_xlim(-3.6, X0 + 4 * CW); ax.set_ylim(n, -0.1)
    ax.axis('off')
    save(fig, os.path.join(OUT_M, 'Fig_robustness.png'))


# ─────────────────────────────────────────────────────────────────────────────
def fr():
    factors = [('hand', 'HAND (m)'), ('tri', 'Terrain ruggedness index'),
               ('elevation', 'Elevation (m)'), ('Distance_to_River', 'Distance to river (m)'),
               ('River_Density', 'River density (km km$^{-2}$)'), ('valley_depth', 'Valley depth (m)')]
    step = 10
    with rasterio.open(REF) as ds:
        inv = ds.read(1)[::step, ::step]; ind = ds.nodata
    ok0 = inv != ind
    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, 3.4), layout='constrained')
    out = []
    for ax, (f, lab) in zip(axs.ravel(), factors):
        with rasterio.open(os.path.join(FEAT, f + '.tif')) as ds:
            a = ds.read(1)[::step, ::step].astype('float64'); nd = ds.nodata
        ok = ok0 & np.isfinite(a) & ((a != nd) if nd is not None else True)
        x, y = a[ok], (inv[ok] == 1)
        e = np.unique(np.quantile(x, np.linspace(0, 1, 21)))
        k = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
        share_area = np.bincount(k, minlength=len(e) - 1) / len(k)
        share_fl = np.bincount(k[y], minlength=len(e) - 1) / max(y.sum(), 1)
        frv = np.where(share_area > 0, share_fl / share_area, np.nan)
        mid = np.array([np.median(x[k == i]) if (k == i).any() else np.nan for i in range(len(e) - 1)])
        ax.plot(100 * np.cumsum(share_area) - 50 * share_area, frv, '-o', ms=2.5, lw=1.0,
                color='#1f4e79')
        ax.axhline(1, color='#888888', lw=0.7, ls='--')
        ax.set_yscale('log'); ax.set_ylim(0.005, 20)
        ax.set_xlabel('percentile of the national grid', fontsize=6.5)
        ax.set_title(lab, fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.3, which='both', lw=0.4)
        for q in (5, 50, 95):
            i = int(np.searchsorted(100 * np.cumsum(share_area), q))
            i = min(i, len(mid) - 1)
        for i in range(len(mid)):
            out.append(dict(factor=f, bin=i + 1, median_value=mid[i], area_share=share_area[i], FR=frv[i]))
    for ax in axs[:, 0]:
        ax.set_ylabel('frequency ratio', fontsize=6.5)
    pd.DataFrame(out).to_csv(os.path.join(A, 'input_audit', 'fr_vingtiles_v2.csv'), index=False)
    save(fig, os.path.join(OUT_S, 'FigS_fr_curves.png'))


# ─────────────────────────────────────────────────────────────────────────────
def catchments():
    import geopandas as gpd
    from scipy.stats import spearmanr
    c = pd.read_csv(os.path.join(A, 'catchment_binary', 'catchment_binary_csi.csv'))
    e = c[c.model == 'Ensemble_mean']
    g = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'CN_zonal_stats_227catchments.gpkg'))
    g = g[['CATCH_ID', 'geometry']].merge(e[['CATCH_ID', 'POD', 'FAR', 'CSI', 'prevalence']],
                                          on='CATCH_ID', how='left')
    fig = plt.figure(figsize=(FIG_W, 3.3), layout='constrained')
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85])
    for k, (col, cmap, lab, vr) in enumerate([('POD', 'Blues', '$POD$', (0.6, 1.0)),
                                               ('FAR', 'Oranges', '$FAR$', (0, 1)),
                                               ('CSI', 'RdYlGn', '$CSI$', (0, 1))]):
        ax = fig.add_subplot(gs[0, k])
        g.plot(column=col, ax=ax, cmap=cmap, vmin=vr[0], vmax=vr[1], edgecolor='white',
               linewidth=0.15, legend=True, missing_kwds={'color': '#d9d9d9'},
               legend_kwds={'orientation': 'horizontal', 'shrink': 0.8, 'pad': 0.01,
                            'aspect': 22, 'label': lab})
        ax.axis('off'); S.panel(ax, 'abc'[k], '')
        a = fig.add_subplot(gs[1, k])
        ok = e[col].notna()
        a.scatter(100 * e.prevalence[ok], e[col][ok], s=5, alpha=0.6, color='#1f4e79', lw=0)
        rho = spearmanr(e.prevalence[ok], e[col][ok])[0]
        a.text(0.97, 0.05 if col != 'FAR' else 0.92, r'$\rho = %+.2f$' % rho,
               transform=a.transAxes, ha='right', va='bottom' if col != 'FAR' else 'top',
               fontsize=6.3)
        a.set_xscale('log'); a.set_xlabel('flood share (%)', fontsize=6.5)
        a.set_ylabel(lab, fontsize=6.5); a.tick_params(labelsize=6); a.grid(alpha=0.3)
        S.panel(a, 'def'[k], '')
    save(fig, os.path.join(OUT_S, 'FigS_catchment_verification.png'))
    print('catchments with a score: %d' % e.CSI.notna().sum())


# ─────────────────────────────────────────────────────────────────────────────
def exposure():
    import geopandas as gpd
    E = os.path.join(A, 'exposure')
    S_ = pd.read_csv(os.path.join(E, 'summary.csv'))
    R = pd.read_csv(os.path.join(E, 'report_rates.csv'))
    U = pd.read_csv(os.path.join(E, 'by_unit.csv'))
    units = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'geo_static.json')).to_crs(3794)
    fig = plt.figure(figsize=(FIG_W, 5.2), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
    # (a) exposure in A and B for three definitions of B
    ax = fig.add_subplot(gs[0, 0])
    var = ['screening (ensemble 0.57)', '>= 3 of 4 learners', 'prevalence threshold (0.885)']
    vlab = ['screening map', '3 of 4 learners', 'prevalence threshold']
    a = S_[(S_.variant == var[0]) & (S_.cls == 'A')].iloc[0]
    xb = np.arange(2); wdt = 0.2
    ax.bar(xb - 1.5 * wdt, [a.buildings / 1e3, a.population / 1e3], wdt, color=INV_C,
           label='inside the inventory')
    for k, (v, l, c) in enumerate(zip(var, vlab, ['#f0a04b', '#e07b39', '#b35806'])):
        bb = S_[(S_.variant == v) & (S_.cls == 'B')].iloc[0]
        ax.bar(xb + (k - 0.5) * wdt, [bb.buildings / 1e3, bb.population / 1e3], wdt, color=c,
               label='outside, flagged: ' + l)
    ax.set_xticks(xb, ['buildings', 'residents'])
    ax.set_ylabel('thousands', fontsize=6.5); ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.6, frameon=False, loc='upper left'); ax.grid(alpha=0.3, axis='y')
    S.panel(ax, 'a', 'Exposure')
    # (b) report rates
    ax = fig.add_subplot(gs[0, 1])
    rr = R[R.reports.isin(['river-flood, all', 'river-flood, Aug 2023', 'wind/snow/ice (comparison)'])]
    lab = {'river-flood, all': 'river flood,\nall dates', 'river-flood, Aug 2023': 'river flood,\nAug 2023',
           'wind/snow/ice (comparison)': 'wind, snow,\nice'}
    cl = {'A': INV_C, 'B': FLAG_C, 'C': '#bdbdbd'}
    names = list(lab)
    for k, c in enumerate(['A', 'B', 'C']):
        v = [rr[(rr.reports == n) & (rr.cls == c)].per_1000_buildings.iloc[0] for n in names]
        ax.bar(np.arange(3) + (k - 1) * 0.26, v, 0.26, color=cl[c],
               label={'A': 'inside inventory', 'B': 'outside, flagged', 'C': 'neither'}[c])
    ax.set_xticks(np.arange(3), [lab[n] for n in names], fontsize=6)
    ax.set_yscale('log'); ax.set_ylabel('report sites per 1 000 buildings', fontsize=6.5)
    ax.tick_params(labelsize=6); ax.grid(alpha=0.3, axis='y', which='both', lw=0.4)
    ax.legend(fontsize=5.6, frameon=False, loc='upper center', ncol=3, columnspacing=0.8,
              handlelength=1.0)
    ax.set_ylim(1, 400)
    S.panel(ax, 'b', 'Reports per 1 000 buildings')
    # (c) unmapped exposed residents by warning unit
    ax = fig.add_subplot(gs[1, :])
    u = units.merge(U, left_on='ime', right_on='ime', how='left')
    u['pop_B_k'] = u.population_B / 1e3
    u.plot(column='pop_B_k', ax=ax, cmap='YlOrRd', edgecolor='white', linewidth=0.4, legend=True,
           missing_kwds={'color': '#d9d9d9'},
           legend_kwds={'orientation': 'horizontal', 'shrink': 0.55, 'pad': 0.01, 'aspect': 30,
                        'label': 'residents on flagged terrain outside the inventory (thousands)'})
    for _, r_ in u.sort_values('pop_B_k', ascending=False).head(3).iterrows():
        pp = r_.geometry.representative_point()
        off = {'Kamniška Bistrica': (-14000, 6000)}.get(r_.ime, (0, 0))
        ax.annotate(r_.ime, (pp.x + off[0], pp.y + off[1]), fontsize=5.8, ha='center', color='k',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.6))
    ax.axis('off'); S.panel(ax, 'c', 'By warning unit')
    save(fig, os.path.join(OUT_M, 'Fig_exposure.png'))


BUILD = {'reports': reports, 'robustness': robustness, 'fr': fr, 'catchments': catchments,
         'exposure': exposure}

if __name__ == '__main__':
    os.makedirs(OUT_M, exist_ok=True); os.makedirs(OUT_S, exist_ok=True)
    for k in (sys.argv[1:] or BUILD):
        BUILD[k]()
