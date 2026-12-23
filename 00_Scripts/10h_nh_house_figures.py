#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10h -- Natural Hazards figure set in the house style (2026-12-02).

Every chart is rebuilt from saved results with /home/arora/manuscripts/tools/pubstyle.py:
Nimbus Sans (Helvetica metrics), 8-9.5 pt at the sn-jnl \\linewidth (5.17 in), Okabe-Ito
colours, bold lower-case panel letters with descriptive text left to the caption, plain
number ticks on log axes, no default grids or framed legends.  Maps that need the national
rasters (Figs 1, 2, 10) and the workflow diagram (Fig. 3) are re-run from the legacy
builders under pubstyle.use(enforce=True), which forces the face and an 8 pt minimum.

    python3 00_Scripts/10h_nh_house_figures.py [names ...]     # default: all

Outputs: Manuscript/NH/figures/{main,supplementary}/<name>.{pdf,png}

The NH figures are frozen at the v1.1.0 results (submitted record).  The report test was corrected on
2026-12-23; the corrected figures are drawn by 10zf_ese_report_figures.py.  Do not rerun fig07 here.
"""
import os, sys, json, warnings, importlib.util
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, NullLocator
import rasterio
from rasterio.windows import from_bounds

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), '/home/arora/manuscripts/tools']  # bundled pubstyle.py first
import pubstyle as P
P.use(enforce=True)

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, '09_Analysis')
FEAT = os.path.join(ROOT, '01_Input_Features')
REF = os.path.join(FEAT, 'Flooded_NoFlood.tif')
PROB = os.path.join(ROOT, '06_Probability_Maps', '10x', 'FSM_%s_probability.tif')
BIN = os.path.join(ROOT, '07_Classified_Maps', '10x', 'FSM_Ensemble_mean_binary.tif')
SITES = os.path.join(ROOT, '00_External_Data', 'exposure', 'report_sites.parquet')
UNITS = os.path.join(ROOT, '00_External_Data', 'geo_static.json')
OUT_M = os.path.join(ROOT, 'Manuscript', 'NH', 'figures', 'main')
OUT_S = os.path.join(ROOT, 'Manuscript', 'NH', 'figures', 'supplementary')
W = P.W_FULL
OI = P.OI
MODELS = ['RF', 'XGBoost', 'CatBoost', 'DNN', 'Ensemble_mean']
LEARNERS = MODELS[:4]
MC = {'RF': OI['blue'], 'XGBoost': OI['vermillion'], 'CatBoost': OI['green'],
      'DNN': OI['purple'], 'Ensemble_mean': OI['black']}
ML = {'RF': 'Random Forest', 'XGBoost': 'XGBoost', 'CatBoost': 'CatBoost', 'DNN': 'DNN',
      'Ensemble_mean': 'Ensemble'}
MK = {'RF': 'o', 'XGBoost': 's', 'CatBoost': 'D', 'DNN': '^', 'Ensemble_mean': 'o'}
INV_C, FLAG_C, NONE_C = '#3b6fa0', '#E69F00', '#BDBDBD'


def save(fig, name, supp=False):
    stem = os.path.join(OUT_S if supp else OUT_M, name)
    P.save(fig, stem)
    print('wrote', os.path.relpath(stem, ROOT) + '.{pdf,png}')


def logticks(ax, axis='y', ticks=(0.01, 0.1, 1, 10), labels=None):
    labels = labels or [('%g' % t) for t in ticks]
    a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(FixedLocator(ticks)); a.set_major_formatter(FixedFormatter(labels))
    a.set_minor_formatter(NullFormatter())


def rhotxt(r):
    return 'ρ = ' + ('%.2f' % r).replace('-', '−')


def national_mask(dec=40):
    with rasterio.open(REF) as ds:
        h, w = ds.height // dec, ds.width // dec
        a = ds.read(1, out_shape=(h, w), resampling=rasterio.enums.Resampling.nearest)
        b, nd = ds.bounds, ds.nodata
    return (a != nd), [b.left, b.left + w * dec * 12.5, b.top - h * dec * 12.5, b.top]


def sample_rasters(xs, ys, models=MODELS):
    out = {}
    for m in models:
        with rasterio.open(PROB % m) as ds:
            a = ds.read(1); nd = ds.nodata
            r, c = rasterio.transform.rowcol(ds.transform, xs, ys)
        r, c = np.asarray(r), np.asarray(c)
        v = a[r, c].astype('float64'); v[v == nd] = np.nan
        out[m] = v; del a
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 4  validation design and ROC curves
# ═════════════════════════════════════════════════════════════════════════════
def fig04():
    from sklearn.metrics import roc_curve, roc_auc_score
    fp = pd.read_parquet(os.path.join(A, 'spatial_cv', '10x', 'fold_predictions.parquet'),
                         columns=['fold', 'x_3794', 'y_3794'])
    cache = os.path.join(ROOT, '05_Results', '10x', 'train_predictions_sampled.parquet')
    if not os.path.exists(cache):
        tr = pd.read_parquet(os.path.join(ROOT, '03_Samples', '10x', 'samples_train.parquet'),
                             columns=['label', 'x_3794', 'y_3794'])
        p = sample_rasters(tr.x_3794.values, tr.y_3794.values)
        pd.DataFrame(dict(label=tr.label.values, **p)).to_parquet(cache, index=False)
    sets = {'train': pd.read_parquet(cache),
            'test': pd.read_parquet(os.path.join(ROOT, '05_Results', '10x', 'holdout_predictions.parquet'))}
    fold_c = [OI['blue'], OI['orange'], OI['green'], OI['purple'], OI['sky']]
    fig = plt.figure(figsize=(W, 4.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1], hspace=0.18, wspace=0.32,
                          left=0.09, right=0.99, top=0.98, bottom=0.08)
    ax = fig.add_subplot(gs[0, :])
    for f in sorted(fp.fold.unique()):
        q = fp[fp.fold == f]
        ax.scatter(q.x_3794, q.y_3794, s=0.05, color=fold_c[int(f) - 1], lw=0, rasterized=True)
    ax.set_aspect('equal'); ax.axis('off')
    ax.legend(handles=[mlines.Line2D([], [], ls='', marker='o', ms=5, color=c, label='Fold %d' % (i + 1))
                       for i, c in enumerate(fold_c)], loc='lower right', ncol=1, handletextpad=0.2)
    P.letter(ax, 'a', x=0.0, y=0.95)
    for k, (key, name) in enumerate((('train', 'Training sample'), ('test', 'Random hold-out'))):
        d = sets[key]; ok = d[MODELS].notna().all(axis=1); d = d[ok]
        a = fig.add_subplot(gs[1, k])
        a.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.6, color=P.INK2)
        for m in MODELS:
            fpr, tpr, _ = roc_curve(d.label, d[m])
            a.plot(fpr, tpr, lw=1.0 if m != 'Ensemble_mean' else 1.3, color=MC[m],
                   label='%s  %.4f' % (ML[m], roc_auc_score(d.label, d[m])))
        a.set_xlim(0, 1); a.set_ylim(0, 1.01); a.set_aspect('equal')
        a.set_xlabel('False positive rate')
        if k == 0:
            a.set_ylabel('True positive rate')
        a.legend(loc='lower right', title=name + ', AUC', alignment='left', handlelength=1.0,
                 frameon=True, facecolor='white', edgecolor='none', framealpha=1)
        P.letter(a, 'bc'[k])
    save(fig, 'Fig04_validation_design_roc')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 5  random hold-out against spatial block CV (dumbbells)
# ═════════════════════════════════════════════════════════════════════════════
def fig05():
    rd = pd.read_csv(os.path.join(ROOT, '08_Validation', 'validation_metrics.csv')).set_index('Model')
    mn = pd.read_csv(os.path.join(A, 'spatial_cv', '10x', 'mean_metrics.csv'))
    mn = mn[mn.threshold_rule == 'national'].set_index('Model')
    mets = [('AUC', 'AUC'), ('CSI', 'CSI'), ('F1', 'F1'), ('Kappa', 'Cohen’s κ')]
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.35), sharey=True,
                            gridspec_kw=dict(wspace=0.12, left=0.17, right=0.99, top=0.9, bottom=0.3))
    y = np.arange(len(MODELS))[::-1]
    for a, (m_, lab) in zip(axs, mets):
        for yy, m in zip(y, MODELS):
            r, s, sd = rd.loc[m, m_], mn.loc[m, m_ + '_mean'], mn.loc[m, m_ + '_std']
            a.plot([s, r], [yy, yy], color=P.OI['light'], lw=2.2, zorder=1, solid_capstyle='round')
            a.errorbar(s, yy, xerr=sd, fmt='o', ms=4.5, color=MC[m], ecolor=MC[m], elinewidth=0.8,
                       capsize=0, zorder=3)
            a.plot(r, yy, 'o', ms=4.5, mfc='white', mec=MC[m], mew=1.0, zorder=3)
        a.set_xlabel(lab); a.set_yticks(y)
        a.set_yticklabels([ML[m] for m in MODELS])
        a.spines['left'].set_visible(a is axs[0]); a.tick_params(axis='y', length=0)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    for a, l in zip(axs, 'abcd'):
        P.letter(a, l, x=0.02 if a is not axs[0] else -0.02, y=1.0)
    fig.legend(handles=[mlines.Line2D([], [], ls='', marker='o', mfc='white', mec='k', label='Random hold-out'),
                        mlines.Line2D([], [], ls='-', marker='o', color='k', lw=0.8,
                                      label='Spatial block CV, mean ± s.d. of five folds')],
               loc='lower center', ncol=2, bbox_to_anchor=(0.57, 0.0))
    save(fig, 'Fig05_random_vs_spatial')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 6  skill by warning unit and Curve Number consistency
# ═════════════════════════════════════════════════════════════════════════════
def fig06():
    import geopandas as gpd
    from scipy.stats import spearmanr
    units = gpd.read_file(UNITS).to_crs(3794)
    sk = pd.read_csv(os.path.join(A, 'arso_units', 'arso_unit_skill.csv'))
    sp = pd.read_csv(os.path.join(A, 'arso_units', 'arso_unit_support.csv'))
    e = sk[sk.model == 'Ensemble_mean'].merge(sp[['unit', 'prevalence']], on='unit')
    u = units.merge(e[['unit', 'AUC', 'CSI_nat', 'reported']], left_on='ime', right_on='unit', how='left')
    u.loc[u.reported != True, ['AUC', 'CSI_nat']] = np.nan
    cn = pd.read_csv(os.path.join(A, 'cn_corroboration', 'catchment_cn_vs_susceptibility.csv'))
    cn = cn[cn.coverage_ok & (cn.n_cells > 0) & cn.cn_avg.notna()]
    r = e[e.reported == True]
    fig = plt.figure(figsize=(W, 6.0))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.15, 0.95, 0.95], hspace=0.55, wspace=1.2,
                          left=0.1, right=0.98, top=0.98, bottom=0.07)
    for k, (col, cmap, lab) in enumerate([('AUC', 'Blues', 'Hold-out AUC'),
                                          ('CSI_nat', 'Oranges', 'Hold-out CSI')]):
        ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3])
        u.plot(column=col, ax=ax, cmap=cmap, edgecolor='white', linewidth=0.3, legend=True,
               missing_kwds={'color': '#e6e6e6', 'edgecolor': 'white', 'hatch': '////'},
               legend_kwds={'orientation': 'horizontal', 'shrink': 0.85, 'pad': 0.02, 'aspect': 22,
                            'label': lab})
        ax.axis('off'); P.letter(ax, 'ab'[k], x=0.02, y=0.92)
    for k, (col, lab) in enumerate([('AUC', 'Hold-out AUC'), ('CSI_nat', 'Hold-out CSI')]):
        a = fig.add_subplot(gs[1, 3 * k:3 * k + 3])
        a.scatter(100 * r.prevalence, r[col], s=14, color=[OI['blue'], OI['vermillion']][k], lw=0)
        rho = spearmanr(r.prevalence, r[col])[0]
        a.text(0.04, 0.06, rhotxt(rho), transform=a.transAxes, va='bottom')
        a.set_xlabel('Flood share of held-out sample (%)'); a.set_ylabel(lab)
        P.letter(a, 'cd'[k])
    for k, (col, lab) in enumerate([('cn_dry', 'CN, dry (AMC I)'), ('cn_avg', 'CN, average (AMC II)'),
                                    ('cn_wet', 'CN, wet (AMC III)')]):
        a = fig.add_subplot(gs[2, 2 * k:2 * k + 2])
        a.scatter(cn[col], 100 * cn.flood_frac, s=6, alpha=0.7, color=OI['blue'], lw=0)
        bb = np.polyfit(cn[col], 100 * cn.flood_frac, 1); xg = np.linspace(cn[col].min(), cn[col].max(), 50)
        a.plot(xg, np.polyval(bb, xg), color=OI['vermillion'], lw=1.0)
        a.text(0.04, 0.94, rhotxt(spearmanr(cn[col], cn.flood_frac)[0]),
               transform=a.transAxes, va='top')
        a.set_xlabel(lab); a.set_ylim(bottom=-2)
        if k == 0:
            a.set_ylabel('Flood-prone area (%)')
        P.letter(a, 'efg'[k])
    save(fig, 'Fig06_spatial_skill_and_cn')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 7  independent validation: frequency ratio by decile and AUC by model
# ═════════════════════════════════════════════════════════════════════════════
def fig07():
    fr = pd.read_csv(os.path.join(A, 'incident_reports', 'fr_by_decile.csv'))
    ci = pd.read_csv(os.path.join(A, 'incident_baselines', 'auc_ci.csv')).set_index('model')
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.55,
                            left=0.1, right=0.98, top=0.93, bottom=0.3))
    a = axs[0]
    for col, lab, c, mk in [('riverine_outside_inventory', 'River-flood sites outside inventory', OI['blue'], 'o'),
                            ('riverine_aug2023_outside_inventory', 'of which August 2023', OI['vermillion'], 's'),
                            ('control_wind_snow_ice', 'Wind, snow and ice sites', P.OI['grey'], '^')]:
        a.plot(fr.decile, fr[col], '-' + mk, color=c, ms=3.5, lw=1.0, label=lab)
    a.axhline(1, color=P.INK2, lw=0.6, ls=(0, (3, 2)))
    a.set_yscale('log'); logticks(a, 'y', (0.01, 0.1, 1, 10))
    a.set_xticks(range(1, 11)); a.set_xlabel('Ensemble probability decile')
    a.set_ylabel('Frequency ratio (sites / area)')
    P.letter(a, 'a')
    fig.legend(*a.get_legend_handles_labels(), loc='lower left', ncol=2, bbox_to_anchor=(0.02, 0.0),
               columnspacing=1.0)
    a = axs[1]
    y = np.arange(len(MODELS))[::-1]
    for yy, m in zip(y, MODELS):
        r = ci.loc[m]
        a.errorbar(r.AUC, yy + 0.13, xerr=[[r.AUC - r.CI_lo], [r.CI_hi - r.AUC]], fmt='o', ms=4,
                   color=OI['blue'], elinewidth=0.8)
        a.errorbar(r.AUC_aug2023, yy - 0.13, xerr=[[r.AUC_aug2023 - r.CI_lo_aug], [r.CI_hi_aug - r.AUC_aug2023]],
                   fmt='s', ms=4, color=OI['vermillion'], elinewidth=0.8)
    a.set_yticks(y); a.set_yticklabels([ML[m] for m in MODELS]); a.tick_params(axis='y', length=0)
    a.set_xlim(0.70, 0.79); a.set_xlabel('AUC vs comparison sites')
    a.legend(handles=[mlines.Line2D([], [], ls='', marker='o', color=OI['blue'], label='All dates'),
                      mlines.Line2D([], [], ls='', marker='s', color=OI['vermillion'], label='August 2023')],
             loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=0.8, handletextpad=0.1)
    a.spines['left'].set_visible(False)
    P.letter(a, 'b', x=-0.32)
    save(fig, 'Fig07_incident_validation')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 8  where the reports fall
# ═════════════════════════════════════════════════════════════════════════════
def reports():
    s = pd.read_parquet(SITES)
    r = s[(s.hazard == 'riverine') & (s.inv == 0)].copy()
    land, ext = national_mask()
    G = 5000.0
    r['gx'] = np.floor(r.x / G) * G + G / 2; r['gy'] = np.floor(r.y / G) * G + G / 2
    g = r.groupby(['gx', 'gy']).agg(n=('flagged', 'size'), f=('flagged', 'mean')).reset_index()
    zb = (442247, 101851, 472247, 131851)            # 09_Analysis/incident_reports/zoom_window.txt
    Wz = zb[2] - zb[0]
    with rasterio.open(REF) as ds:
        inv = ds.read(1, window=from_bounds(*zb, ds.transform))
    with rasterio.open(BIN) as ds:
        b = ds.read(1, window=from_bounds(*zb, ds.transform))
    z = np.zeros(inv.shape, np.uint8); z[(b == 1) & (inv == 0)] = 2; z[inv == 1] = 1
    zr = r[(r.x >= zb[0]) & (r.x < zb[2]) & (r.y >= zb[1]) & (r.y < zb[3])].copy()
    C = 250.0
    zr['cx'] = np.floor(zr.x / C) * C + C / 2; zr['cy'] = np.floor(zr.y / C) * C + C / 2
    zc = zr.groupby(['cx', 'cy']).agg(n=('flagged', 'size'), f=('flagged', 'mean')).reset_index()
    cmap = LinearSegmentedColormap.from_list('fl', ['#2c5d8a', '#9ec3e0', '#f4e6b8', '#e8a33d', '#a6430f'])
    fig = plt.figure(figsize=(W, 3.7))
    ax = fig.add_axes([0.0, 0.27, 0.55, 0.70])
    ax.imshow(np.where(land, 1, np.nan), extent=ext, cmap=ListedColormap(['#ececec']), interpolation='nearest')
    sc = ax.scatter(g.gx, g.gy, s=2.5 + 5 * np.sqrt(g.n), c=100 * g.f, cmap=cmap, vmin=0, vmax=100,
                    edgecolor='#444444', linewidth=0.2, zorder=3)
    ax.add_patch(mpatches.Rectangle((zb[0], zb[1]), Wz, Wz, fill=False, ec='k', lw=0.9, zorder=4))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.axis('off')
    P.letter(ax, 'a', x=0.02, y=0.98)
    cax = fig.add_axes([0.03, 0.2, 0.24, 0.022])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.outline.set_linewidth(0.4)
    cb.set_label('Reports on flagged terrain (%)')
    for nn in (1, 10, 50):
        ax.scatter([], [], s=2.5 + 5 * np.sqrt(nn), facecolor='none', edgecolor='#444444', lw=0.5, label=str(nn))
    fig.legend(*ax.get_legend_handles_labels(), title='Reports per 5 km cell', loc='center left',
               bbox_to_anchor=(0.31, 0.175), ncol=3, columnspacing=0.6, handletextpad=0.1, alignment='left')
    ax2 = fig.add_axes([0.57, 0.27, 0.43, 0.70])
    ax2.imshow(z, extent=[zb[0], zb[2], zb[1], zb[3]], cmap=ListedColormap(['white', INV_C, FLAG_C]),
               vmin=0, vmax=2, interpolation='nearest')
    hit = zc.f >= 0.5
    ax2.scatter(zc.cx[hit], zc.cy[hit], s=3 + 2.5 * zc.n[hit], color='#a6430f', edgecolor='k', lw=0.2, zorder=3)
    ax2.scatter(zc.cx[~hit], zc.cy[~hit], s=3 + 2.5 * zc.n[~hit], facecolor='white', edgecolor='k', lw=0.4, zorder=3)
    ax2.set_xlim(zb[0], zb[2]); ax2.set_ylim(zb[1], zb[3]); ax2.set_aspect('equal')
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    x0 = zb[0] + 1500
    ax2.add_patch(mpatches.Rectangle((x0 - 600, zb[1] + 700), 6200, 2100, color='white', alpha=0.85, lw=0, zorder=4))
    ax2.plot([x0, x0 + 5000], [zb[1] + 1300] * 2, color='k', lw=1.5, zorder=5)
    ax2.text(x0 + 2500, zb[1] + 1700, '5 km', ha='center', va='bottom', zorder=5)
    P.letter(ax2, 'b', x=-0.02, y=1.0)
    hs = [mpatches.Patch(color=INV_C, label='Flood inventory'),
          mpatches.Patch(color=FLAG_C, label='Flagged, outside inventory'),
          mlines.Line2D([], [], ls='', marker='o', color='#a6430f', mec='k', mew=0.2, ms=4.5,
                        label='Reports mostly on flagged cells'),
          mlines.Line2D([], [], ls='', marker='o', mfc='white', mec='k', mew=0.4, ms=4.5,
                        label='Reports mostly not flagged')]
    ax2.legend(handles=hs, loc='upper left', bbox_to_anchor=(-0.02, -0.01), ncol=1,
               handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    save(fig, 'Fig_reports_map')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 9  SHAP rank stability
# ═════════════════════════════════════════════════════════════════════════════
NAMES = {'hand': 'HAND', 'Pedoloska_grouped': 'Soil type', 'elevation': 'Elevation', 'tri': 'TRI',
         'lito_poly_250_d96_grouped': 'Lithology', 'valley_depth': 'Valley depth',
         'slovenia_annual_max_daily_p90_3794_12m5': 'Rainfall P90', 'Hgk_grouped': 'Hydrogeological soil',
         'Distance_to_River': 'Distance to river', 'ls_factor': 'LS factor', 'River_Density': 'River density',
         'LULC': 'Land use', 'twi': 'TWI', 'Distance_to_Road': 'Distance to road', 'aspect': 'Aspect',
         'flow_accumulation': 'Flow accumulation', 'drainage_density': 'Drainage density',
         'profile_curvature': 'Profile curvature', 'spi': 'SPI', 'plan_curvature': 'Plan curvature'}


def fig09():
    D = pd.read_csv(os.path.join(A, 'shap', 'shap_importance_all_sizes.csv'))
    D['rank'] = D.groupby(['SampleSize', 'Model']).MeanAbsSHAP.rank(ascending=False, method='first').astype(int)
    order = D.groupby('Feature')['rank'].mean().sort_values().index.tolist()
    sizes = ['1x', '2x', '3x', '4x', '10x']
    cmap = LinearSegmentedColormap.from_list('rk', ['#08306b', '#4a86c0', '#c6dbef', '#f7f7f7'])
    fig, axs = plt.subplots(1, 4, figsize=(W, 4.6), sharey=True,
                            gridspec_kw=dict(wspace=0.06, left=0.25, right=0.99, top=0.95, bottom=0.08))
    for ax, m in zip(axs, LEARNERS):
        M = D[D.Model == m].pivot(index='Feature', columns='SampleSize', values='rank').loc[order, sizes].values
        ax.imshow(M, cmap=cmap, vmin=1, vmax=20, aspect='auto')
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, str(v), ha='center', va='center', color='white' if v <= 5 else P.INK)
        ax.set_title(ML[m], loc='center'); ax.set_xticks(range(5), ['1', '2', '3', '4', '10'])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_yticks(range(len(order)), [NAMES.get(f, f) for f in order])
    fig.text(0.62, 0.015, 'Sampling configuration (× 50 000 points per class)', ha='center')
    save(fig, 'Fig08_shap_rank_stability')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 11  choosing the threshold
# ═════════════════════════════════════════════════════════════════════════════
def fig11():
    C = pd.read_csv(os.path.join(A, 'operating_curve', 'curve.csv'))
    sets = [('balanced sampling (adopted)', OI['blue'], 'Balanced sampling (adopted)'),
            ('hard-negative sampling (sensitivity test)', OI['vermillion'], 'Low-terrain non-flood sampling')]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=0.35, left=0.09, right=0.98,
                            top=0.95, bottom=0.3))
    a = axs[0]
    for key, c, lab in sets:
        g = C[C.set == key]
        a.plot(g.threshold, g.CSI, '-', color=c, lw=1.2)
        a.plot(g.threshold, g.reports_flagged, '--', color=c, lw=1.0)
    for t in (0.57, 0.885):
        a.axvline(t, color=P.INK2, lw=0.5, ls=':')
    a.text(0.57, 1.01, '0.57', transform=a.get_xaxis_transform(), ha='center', va='bottom')
    a.text(0.885, 1.01, '0.885', transform=a.get_xaxis_transform(), ha='center', va='bottom')
    a.set_xlabel('Threshold on ensemble probability'); a.set_ylabel('CSI, or share of reports flagged')
    a.set_ylim(0, 0.92); P.letter(a, 'a', y=1.04)
    a = axs[1]
    for key, c, lab in sets:
        g = C[C.set == key]
        a.plot(g.reports_flagged, g.CSI, '-', color=c, lw=1.2)
    g = C[C.set == sets[0][0]].set_index('threshold')
    for t, lab, off in ((0.57, 'Screening map', (8, 6)), (0.885, 'Area estimate', (8, 4))):
        row = g.iloc[np.argmin(np.abs(g.index.values - t))]
        a.plot(row.reports_flagged, row.CSI, 'o', ms=4.5, color=OI['blue'], mec='white', mew=0.6, zorder=4)
        a.annotate(lab, (row.reports_flagged, row.CSI), xytext=off, textcoords='offset points')
    a.set_xlabel('Share of independent reports flagged'); a.set_ylabel('CSI against inventory')
    P.letter(a, 'b', y=1.04)
    fig.legend(handles=[mlines.Line2D([], [], color=OI['blue'], label=sets[0][2]),
                        mlines.Line2D([], [], color=OI['vermillion'], label=sets[1][2]),
                        mlines.Line2D([], [], color='k', label='CSI against inventory'),
                        mlines.Line2D([], [], color='k', ls='--', label='Reports flagged (a only)')],
               loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2)
    save(fig, 'Fig10_operating_curve')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 12  exposure
# ═════════════════════════════════════════════════════════════════════════════
def exposure():
    import geopandas as gpd
    E = os.path.join(A, 'exposure')
    S_ = pd.read_csv(os.path.join(E, 'summary.csv'))
    R = pd.read_csv(os.path.join(E, 'report_rates.csv'))
    U = pd.read_csv(os.path.join(E, 'by_unit.csv'))
    units = gpd.read_file(UNITS).to_crs(3794)
    rows = [('Inside the inventory', S_[(S_.variant == 'screening (ensemble 0.57)') & (S_.cls == 'A')].iloc[0], INV_C),
            ('Outside, flagged by screening map', S_[(S_.variant == 'screening (ensemble 0.57)') & (S_.cls == 'B')].iloc[0], FLAG_C),
            ('Outside, flagged by ≥ 3 of 4 learners', S_[(S_.variant == '>= 3 of 4 learners') & (S_.cls == 'B')].iloc[0], '#c98a1c'),
            ('Outside, flagged at prevalence threshold', S_[(S_.variant == 'prevalence threshold (0.885)') & (S_.cls == 'B')].iloc[0], '#8a5a0b')]
    fig = plt.figure(figsize=(W, 6.1))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.95, 0.8, 1.55], hspace=0.62, wspace=0.08,
                          left=0.37, right=0.9, top=0.97, bottom=0.04)
    y = np.arange(len(rows))[::-1]
    for k, (col, lab, sc) in enumerate([('buildings', 'Buildings (thousands)', 1e3),
                                        ('population', 'Residents (thousands)', 1e3)]):
        a = fig.add_subplot(gs[0, k])
        v = [r[1][col] / sc for r in rows]
        a.barh(y, v, height=0.62, color=[r[2] for r in rows])
        for yy, vv in zip(y, v):
            a.text(vv + max(v) * 0.02, yy, '%.0f' % vv, va='center')
        a.set_xlim(0, max(v) * 1.25); a.set_xlabel(lab)
        a.set_yticks(y); a.set_yticklabels([r[0] for r in rows] if k == 0 else [])
        a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False)
        if k == 0:
            P.letter(a, 'a', x=-1.25, y=1.0)
    # (b) report rates, dot plot
    a = fig.add_subplot(gs[1, :])
    groups = [('river-flood, all', 'River-flood reports, all dates'),
              ('river-flood, Aug 2023', 'River-flood reports, August 2023'),
              ('wind/snow/ice (comparison)', 'Wind, snow and ice reports')]
    cl = {'A': (INV_C, 'Inside the inventory'), 'B': (FLAG_C, 'Outside, flagged'),
          'C': ('#7f7f7f', 'Outside, not flagged')}
    yy = np.arange(3)[::-1]
    dy = {'A': 0.14, 'B': 0.0, 'C': -0.14}
    for yv, (key, lab) in zip(yy, groups):
        vals = {c: R[(R.reports == key) & (R.cls == c)].per_1000_buildings.iloc[0] for c in 'ABC'}
        for c in 'ABC':
            a.plot(vals[c], yv + dy[c], 'o', ms=6, color=cl[c][0], mec='white', mew=0.5, zorder=3)
        a.plot([vals['C'], vals['B']], [yv - 0.07] * 2, color=P.OI['light'], lw=1.5, zorder=1)
        a.text(1.01, yv, '%.1f\u00d7' % (vals['B'] / vals['C']), transform=a.get_yaxis_transform(), va='center')
    a.text(1.01, 2.45, 'Flagged vs\nnot flagged', transform=a.get_yaxis_transform(), va='bottom',
           color=P.INK2, linespacing=1.0)
    a.set_xscale('log'); logticks(a, 'x', (1, 2, 5, 10, 20, 50), None)
    a.set_xlim(1.5, 70); a.set_ylim(-0.45, 2.45)
    a.set_yticks(yy); a.set_yticklabels([g[1] for g in groups]); a.tick_params(axis='y', length=0)
    a.spines['left'].set_visible(False)
    a.set_xlabel('Report sites per 1 000 buildings')
    a.legend(handles=[mlines.Line2D([], [], ls='', marker='o', ms=6, color=cl[c][0], label=cl[c][1]) for c in 'ABC'],
             loc='upper center', bbox_to_anchor=(0.45, -0.42), ncol=3, columnspacing=1.0, handletextpad=0.2)
    P.letter(a, 'b', x=-0.62, y=1.02)
    # (c) map, labels outside the country, legend to the right
    a = fig.add_axes([0.0, 0.02, 0.74, 0.31])
    u = units.merge(U, on='ime', how='left'); u['k'] = u.population_B / 1e3
    bins = [0, 5, 10, 20, 40, 80]
    cols = ['#fbf3dd', '#f5d58e', '#e8a33d', '#c8691b', '#8c3a0b']
    u['c'] = np.digitize(u.k.fillna(0), bins[1:-1])
    u.plot(color=[cols[i] for i in u.c], ax=a, edgecolor='white', linewidth=0.5)
    a.axis('off')
    b0 = u.total_bounds; wx, hy = b0[2] - b0[0], b0[3] - b0[1]
    place = {'Ljubljanica': (b0[0] - 0.04 * wx, b0[1] + 0.42 * hy, 'right'),
             'Kamniška Bistrica': (b0[0] + 0.30 * wx, b0[3] + 0.10 * hy, 'right'),
             'Savinja': (b0[0] + 0.62 * wx, b0[3] + 0.10 * hy, 'left')}
    for _, r_ in u.sort_values('k', ascending=False).head(3).iterrows():
        p = r_.geometry.representative_point(); tx, ty, ha = place.get(r_.ime, (b0[2], b0[3], 'left'))
        a.annotate('%s, %.0f 000' % (r_.ime, r_.k), (p.x, p.y), xytext=(tx, ty), ha=ha, va='center',
                   arrowprops=dict(arrowstyle='-', lw=0.5, color=P.INK, shrinkA=1, shrinkB=0))
    a.set_xlim(b0[0] - 0.36 * wx, b0[2] + 0.02 * wx); a.set_ylim(b0[1] - 0.02 * hy, b0[3] + 0.2 * hy)
    lg = fig.add_axes([0.75, 0.04, 0.24, 0.25]); lg.axis('off')
    lg.legend(handles=[mpatches.Patch(color=c, label=('%d\u2013%d' % (bins[i], bins[i + 1]))) for i, c in enumerate(cols)],
              title='Residents on flagged\nterrain outside the\ninventory (thousands)', loc='lower left',
              alignment='left', handlelength=1.0)
    P.letter(a, 'c', x=0.02, y=0.98)
    save(fig, 'Fig_exposure')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 13  robustness: three dot-plot panels, each against its own reference
# ═════════════════════════════════════════════════════════════════════════════
def robustness():
    tr = {'50 km blocks': [(.970, .802), (.964, .687), (.966, .780), (.964, .801), (.969, .776)],
          '+ 5 km buffer': [(.967, .773), (.962, .650), (.963, .743), (.957, .743), (.966, .721)],
          'Whole regime withheld': [(.967, .802), (.959, .701), (.963, .787), (.956, .769), (.965, .767)],
          'Block grid shifted 25 km': [(.974, .854), (.972, .808), (.974, .839), (.972, .844), (.975, .843)]}
    dm = [('12.5 m, screening threshold', 0.536, 42.3), ('Aggregated to 25 m', 0.537, 41.8),
          ('Aggregated to 50 m', 0.539, 40.8), ('Aggregated to 100 m', 0.539, 36.9),
          ('Prevalence threshold (0.885)', 0.687, 8.9), ('Low-terrain non-flood sampling', 0.678, 12.7)]
    rp = [('All dates (5 019 sites)', 0.732, 0.725, 0.738), ('August 2023 only', 0.765, 0.757, 0.772),
          ('Other dates only', 0.680, None, None), ('Comparison matched by elevation', 0.749, None, None),
          ('Wind sites only', 0.727, None, None), ('Snow sites only', 0.748, None, None),
          ('Ice sites only', 0.822, None, None), ('HAND alone, no model', 0.688, None, None)]
    fig = plt.figure(figsize=(W, 6.3))
    gs = fig.add_gridspec(3, 2, height_ratios=[4.6, 6, 8], hspace=0.8, wspace=0.14,
                          left=0.38, right=0.97, top=0.91, bottom=0.07)
    # (a) transfer, per learner
    rows = list(tr)[::-1]
    for k, (j, lab, xl) in enumerate([(0, 'AUC', (0.953, 0.978)), (1, 'CSI', (0.62, 0.88))]):
        a = fig.add_subplot(gs[0, k])
        for yi, name in enumerate(rows):
            vals = tr[name]
            a.plot([min(v[j] for v in vals[:4]), max(v[j] for v in vals[:4])], [yi, yi],
                   color=P.OI['light'], lw=1.6, zorder=1)
            for m, v in zip(MODELS, vals):
                a.plot(v[j], yi, MK[m], ms=4.2 if m != 'Ensemble_mean' else 5.5, color=MC[m],
                       mec='white' if m != 'Ensemble_mean' else 'k', mew=0.4, zorder=3 if m != 'Ensemble_mean' else 4)
        ref = tr['50 km blocks'][4][j]
        a.axvline(ref, color=P.INK2, lw=0.5, ls=(0, (3, 2)), zorder=0)
        a.set_xlim(*xl); a.set_ylim(-0.6, len(rows) - 0.4); a.set_xlabel(lab)
        a.set_yticks(range(len(rows))); a.set_yticklabels(rows if k == 0 else [])
        a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        if k == 0:
            P.letter(a, 'a', x=-0.95, y=1.02)
            a.text(-0.95, 1.02, '   Transfer to withheld terrain', transform=a.transAxes, va='bottom', ha='left')
    hs = [mlines.Line2D([], [], ls='', marker=MK[m], ms=4.5 if m != 'Ensemble_mean' else 5.5, color=MC[m],
                        mec='k' if m == 'Ensemble_mean' else 'white', mew=0.4, label=ML[m]) for m in MODELS]
    fig.legend(handles=hs, loc='upper center', ncol=5, bbox_to_anchor=(0.62, 1.0), columnspacing=0.8,
               handletextpad=0.1)
    # (b) delivered map
    rows = dm[::-1]
    for k, (j, lab, xl) in enumerate([(1, 'CSI against inventory', (0.5, 0.72)),
                                      (2, 'Independent reports flagged (%)', (0, 48))]):
        a = fig.add_subplot(gs[1, k])
        ref = dm[0][j]
        a.axvline(ref, color=P.INK2, lw=0.5, ls=(0, (3, 2)), zorder=0)
        for yi, r in enumerate(rows):
            isref = r[0] == dm[0][0]
            a.plot([ref, r[j]], [yi, yi], color=P.OI['light'], lw=1.6, zorder=1)
            a.plot(r[j], yi, 'o', ms=5, mfc='white' if isref else 'k', mec='k', mew=0.8, zorder=3)
            left = (j == 2 and r[j] > 25) or (j == 1 and r[j] > 0.6)
            a.text(r[j] + (xl[1] - xl[0]) * (-0.045 if left else 0.045), yi,
                   ('%.3f' % r[j]) if j == 1 else ('%.1f' % r[j]), va='center', ha='right' if left else 'left')
        a.set_xlim(*xl); a.set_ylim(-0.6, len(rows) - 0.4); a.set_xlabel(lab)
        a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows] if k == 0 else [])
        a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False)
        if k == 0:
            P.letter(a, 'b', x=-0.95, y=1.02)
            a.text(-0.95, 1.02, '   Delivered ensemble map, true base rate', transform=a.transAxes,
                   va='bottom', ha='left')
    # (c) independent reports
    a = fig.add_subplot(gs[2, :])
    rows = rp[::-1]
    ref = rp[0][1]
    a.axvline(ref, color=P.INK2, lw=0.5, ls=(0, (3, 2)), zorder=0)
    for yi, (lab, v, lo, hi) in enumerate(rows):
        isref = lab == rp[0][0]
        base = 'HAND' in lab
        a.plot([ref, v], [yi, yi], color=P.OI['light'], lw=1.6, zorder=1)
        if lo is not None:
            a.plot([lo, hi], [yi, yi], color='k', lw=0.9, zorder=2)
        a.plot(v, yi, 'o', ms=5, mfc='white' if isref else (P.OI['grey'] if base else 'k'),
               mec=P.OI['grey'] if base else 'k', mew=0.8, zorder=3)
        if isref:
            a.text(v, yi + 0.3, '%.3f' % v, va='bottom', ha='center')
        else:
            a.text(max(v, hi or v) + 0.004, yi, '%.3f' % v, va='center', ha='left',
                   bbox=dict(facecolor='white', edgecolor='none', pad=0.3))
    a.set_xlim(0.66, 0.84); a.xaxis.set_major_locator(FixedLocator([0.68, 0.72, 0.76, 0.80, 0.84])); a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_xlabel('AUC, river-flood report sites vs comparison sites')
    a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows])
    a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False)
    P.letter(a, 'c', x=-0.475, y=1.02)
    a.text(-0.475, 1.02, '   Independent reports, ensemble', transform=a.transAxes, va='bottom', ha='left')
    save(fig, 'Fig_robustness')


# ═════════════════════════════════════════════════════════════════════════════
# Supplementary charts
# ═════════════════════════════════════════════════════════════════════════════
def s_heatmap():
    c = pd.read_csv(os.path.join(ROOT, '02_Collinearity', 'correlation_final.csv'), index_col=0)
    nominal = ['Pedoloska_grouped', 'lito_poly_250_d96_grouped', 'Hgk_grouped', 'LULC']
    keep = [k for k in c.index if k not in nominal]
    c = c.loc[keep, keep]
    lab = [NAMES.get(k, k) for k in c.index]
    n = len(c)
    fig, ax = plt.subplots(figsize=(W, W * 0.92))
    M = np.where(np.tril(np.ones((n, n), bool)), c.values, np.nan)
    im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v) and i != j:
            ax.text(j, i, ('%.1f' % v).replace('0.', '.').replace('-.', '−.'), ha='center', va='center',
                    color='white' if abs(v) > 0.6 else P.INK)
    ax.set_xticks(range(n), lab, rotation=55, ha='right'); ax.set_yticks(range(n), lab)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02); cb.set_label('Pearson r'); cb.outline.set_linewidth(0.4)
    save(fig, 'FigS01_correlation_heatmap', supp=True)


def s_transfer():
    thr = json.load(open(os.path.join(A, 'aoa', 'summary.json')))['threshold']
    with rasterio.open(os.path.join(A, 'aoa', 'DI_100m.tif')) as d:
        di = d.read(1, masked=True); b = d.bounds
    fig = plt.figure(figsize=(W, 4.9))
    ax = fig.add_axes([0.0, 0.47, 0.68, 0.52])
    bins = [0, 0.25 * thr, 0.5 * thr, 0.75 * thr, thr, 10]
    cols = ['#deebf7', '#9ecae1', '#4292c6', '#08519c', OI['vermillion']]
    cls = np.ma.masked_array(np.digitize(di.filled(0), bins[1:-1]), di.mask)
    ax.imshow(cls, cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(-0.5, 5), 5),
              extent=(b.left, b.right, b.bottom, b.top), interpolation='nearest')
    ax.set_axis_off(); P.letter(ax, 'a', x=0.02, y=0.95)
    ax.legend(handles=[mpatches.Patch(color=c, label=l) for c, l in
                       zip(cols, ['0–25 % of threshold', '25–50 %', '50–75 %', '75–100 %',
                                  'Outside the area of applicability'])],
              title='Dissimilarity index', loc='center left', bbox_to_anchor=(1.0, 0.5), alignment='left',
              handlelength=1.0)
    a = fig.add_axes([0.33, 0.1, 0.62, 0.3])
    F = []
    e = pd.read_csv(os.path.join(A, 'spatial_cv', '10x', 'per_fold_metrics.csv'))
    e = e[(e.Model == 'Ensemble_mean') & (e.threshold_rule == 'national')]
    F.append(('50 km block CV', e.Fold.astype(str).values, e.AUC.values))
    for mode, lab in (('buffer5000', 'Block CV, 5 km buffer'), ('regime', 'Leave one regime out')):
        r = pd.read_csv(os.path.join(A, 'transfer', mode, 'per_fold_metrics.csv'))
        r = r[(r.model == 'Ensemble_mean') & (r.rule == 'national')]
        F.append((lab, r.fold.astype(str).values, r.AUC.values))
    F = F[::-1]
    for i, (lab, names, auc) in enumerate(F):
        o = np.argsort(auc); names, auc = names[o], auc[o]
        yy = np.full(len(auc), float(i)) + np.linspace(-0.22, 0.22, len(auc))
        a.plot(auc, yy, 'o', ms=4.5, color=OI['blue'], mec='white', mew=0.5)
        a.plot([auc.mean()] * 2, [i - 0.33, i + 0.33], color='k', lw=1.3)
        if 'regime' in lab:
            for n_, v, y_ in zip(names, auc, yy):
                if v < 0.97:
                    a.annotate(n_, (v, y_), xytext=(0, -12), textcoords='offset points', ha='center', va='top')
    a.set_yticks(range(len(F))); a.set_yticklabels([f[0] for f in F]); a.tick_params(axis='y', length=0)
    a.spines['left'].set_visible(False); a.set_xlabel('Ensemble AUC on the held-out fold or regime')
    P.letter(a, 'b', x=-0.48, y=1.0)
    save(fig, 'FigS02_transferability', supp=True)


def s_resolution():
    R = pd.read_csv(os.path.join(A, 'resolution', 'metrics.csv'))
    S_ = R[R.threshold_rule == 'screening']
    panels = [('AUC_frac', 'AUC'), ('CSI_frac', 'CSI'), ('flagged_km2', 'Flagged area (km²)'),
              ('Jaccard', 'Jaccard index vs 12.5 m map'), ('reports_flagged', 'Reports flagged'),
              ('report_AUC', 'Report AUC')]
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.0), gridspec_kw=dict(hspace=0.45, wspace=0.55,
                            left=0.1, right=0.98, top=0.95, bottom=0.21))
    for a, (col, lab), l in zip(axs.ravel(), panels, 'abcdef'):
        for m in MODELS:
            g = S_[(S_.model == m) & (S_['agg'] == 'mean')].sort_values('res_m')
            a.plot(g.res_m, g[col], '-' + MK[m], ms=3, lw=1.0 if m != 'Ensemble_mean' else 1.4, color=MC[m])
            if m == 'Ensemble_mean':
                g2 = pd.concat([g[g.res_m == 12.5], S_[(S_.model == m) & (S_['agg'] == 'max')]]).sort_values('res_m')
                a.plot(g2.res_m, g2[col], ':', marker='s', ms=3, lw=1.0, color='k', mfc='white')
        a.set_xscale('log', base=2); a.set_xticks([12.5, 25, 50, 100]); a.set_xticklabels(['12.5', '25', '50', '100'])
        a.xaxis.set_minor_locator(NullLocator())
        a.set_ylabel(lab); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        P.letter(a, l)
    for a in axs[1]:
        a.set_xlabel('Output cell size (m)')
    fig.legend(handles=[mlines.Line2D([], [], color=MC[m], marker=MK[m], ms=3, label=ML[m]) for m in MODELS] +
                       [mlines.Line2D([], [], color='k', ls=':', marker='s', mfc='white', ms=3,
                                      label='Ensemble, maximum aggregation')],
               loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig, 'FigS03_resolution', supp=True)


def s_seed():
    d = pd.read_csv(os.path.join(ROOT, '05_Results', 'exploratory_studies', 'dnn_seed_variation.csv'))
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw=dict(wspace=0.4, left=0.1, right=0.98,
                            top=0.92, bottom=0.22))
    for a, (col, lab), l in zip(axs, [('AUC', 'Hold-out AUC'), ('CSI', 'Hold-out CSI')], 'ab'):
        a.plot(d.seed, d[col], 'o', ms=4.5, color=OI['purple'])
        a.axhline(d[col].mean(), color='k', lw=0.8)
        a.axhspan(d[col].mean() - d[col].std(), d[col].mean() + d[col].std(), color=P.OI['light'], lw=0, zorder=0)
        a.set_xlabel('Random seed'); a.set_ylabel(lab); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        a.ticklabel_format(axis='y', useOffset=False)
        P.letter(a, l)
    save(fig, 'FigS04_dnn_seed_variation', supp=True)


def s_fr():
    factors = [('hand', 'HAND (m)'), ('tri', 'Terrain ruggedness index'), ('elevation', 'Elevation (m)'),
               ('Distance_to_River', 'Distance to river (m)'), ('River_Density', 'River density'),
               ('valley_depth', 'Valley depth (m)')]
    T = pd.read_csv(os.path.join(A, 'input_audit', 'fr_vingtiles_v2.csv'))
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharey=True,
                            gridspec_kw=dict(hspace=0.62, wspace=0.12, left=0.1, right=0.98, top=0.93, bottom=0.11))
    for a, (f, lab), l in zip(axs.ravel(), factors, 'abcdef'):
        g = T[T.factor == f]
        x = 100 * (np.cumsum(g.area_share) - g.area_share / 2)
        a.plot(x, g.FR, '-o', ms=2.8, lw=0.9, color=OI['blue'])
        a.axhline(1, color=P.INK2, lw=0.5, ls=(0, (3, 2)))
        a.set_yscale('log'); a.set_ylim(0.005, 20); logticks(a, 'y', (0.01, 0.1, 1, 10))
        a.set_xlim(0, 100); a.set_xticks([0, 25, 50, 75, 100]); a.set_title(lab, loc='left', x=0.1)
        P.letter(a, l, x=0.06, y=1.0)
    for a in axs[1]:
        a.set_xlabel('Percentile of national grid')
    for a in axs[:, 0]:
        a.set_ylabel('Frequency ratio')
    save(fig, 'FigS_fr_curves', supp=True)


def s_catchments():
    import geopandas as gpd
    from scipy.stats import spearmanr
    c = pd.read_csv(os.path.join(A, 'catchment_binary', 'catchment_binary_csi.csv'))
    e = c[c.model == 'Ensemble_mean']
    g = gpd.read_file(os.path.join(ROOT, '00_External_Data', 'CN_zonal_stats_227catchments.gpkg'))
    g = g[['CATCH_ID', 'geometry']].merge(e[['CATCH_ID', 'POD', 'FAR', 'CSI', 'prevalence']], on='CATCH_ID', how='left')
    fig = plt.figure(figsize=(W, 3.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.9], hspace=0.45, wspace=0.45,
                          left=0.09, right=0.98, top=0.97, bottom=0.12)
    for k, (col, cmap, vr) in enumerate([('POD', 'Blues', (0.6, 1)), ('FAR', 'Oranges', (0, 1)),
                                        ('CSI', 'Greens', (0, 1))]):
        ax = fig.add_subplot(gs[0, k])
        g.plot(column=col, ax=ax, cmap=cmap, vmin=vr[0], vmax=vr[1], edgecolor='white', linewidth=0.15,
               legend=True, missing_kwds={'color': '#e6e6e6'},
               legend_kwds={'orientation': 'horizontal', 'shrink': 0.9, 'pad': 0.02, 'aspect': 18, 'label': col})
        ax.axis('off'); P.letter(ax, 'abc'[k], x=0.05, y=0.92)
        a = fig.add_subplot(gs[1, k])
        ok = e[col].notna()
        a.scatter(100 * e.prevalence[ok], e[col][ok], s=5, alpha=0.7, color=OI['blue'], lw=0)
        rho = spearmanr(e.prevalence[ok], e[col][ok])[0]
        a.text(0.04, 0.06 if col != 'FAR' else 0.94, rhotxt(rho), transform=a.transAxes,
               va='bottom' if col != 'FAR' else 'top')
        a.set_xscale('log'); logticks(a, 'x', (0.01, 0.1, 1, 10, 100))
        a.set_xlabel('Flood share (%)'); a.set_ylabel(col); P.letter(a, 'def'[k])
    save(fig, 'FigS_catchment_verification', supp=True)


# ═════════════════════════════════════════════════════════════════════════════
# Legacy map builders under the enforced house style
# ═════════════════════════════════════════════════════════════════════════════
def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def legacy():
    import _figstyle as S
    S.FIG_W = W
    f = _load('f10s', '10s_jem_final_figures.py')
    f.FIG_W = W; f.OUT_M = OUT_M; f.DPI = P.DPI
    f.save = lambda fig, path, dpi=P.DPI, **kw: P.save(fig, os.path.splitext(path)[0])
    plt.rcParams.update(P.RC)
    f.fig01()
    z = _load('f10z', '10z_jhydrol_figures.py')
    z.OUT_M = OUT_M
    z.fig02(); z.fig03()
    t = _load('f10t', '10t_jfrm_v2_figures.py')
    for k in ('OUT_M', 'J_M', 'OUT'):
        if hasattr(t, k):
            setattr(t, k, OUT_M)
    t.v2_fig_maps()


BUILD = {'fig04': fig04, 'fig05': fig05, 'fig06': fig06, 'fig07': fig07, 'reports': reports,
         'fig09': fig09, 'fig11': fig11, 'exposure': exposure, 'robustness': robustness,
         's_heatmap': s_heatmap, 's_transfer': s_transfer, 's_resolution': s_resolution,
         's_seed': s_seed, 's_fr': s_fr, 's_catchments': s_catchments, 'legacy': legacy}

# ═════════════════════════════════════════════════════════════════════════════
# Fig. 3  workflow, plain flow chart (no icons, no filled cards)
# ═════════════════════════════════════════════════════════════════════════════
def fig03():
    rows = [('A', 'Data and common grid', '2.1–2.5', OI['blue'],
             [('Conditioning data', 'DEM, hydrography, roads, soils,\ngeology, rainfall, land use'),
              ('Flood inventory', 'frequent, rare and extremely\nrare zones; 5.6 % of cells'),
              ('Input audit', 'flow-path HAND, routed flow\naccumulation, repaired codes')]),
            ('B', 'Factor screening', '2.3', OI['blue'],
             [('24 candidates', 'terrain, hydrology, climate,\nsubstrate, cover'),
              ('Iterative VIF', 'remove highest, recompute,\nstop below 10'),
              ('20 factors', 'maximum VIF 3.98')]),
            ('C', 'Sampling and training', '3.1', OI['orange'],
             [('5 nested samples', '50 000–500 000 per class,\nbalanced, 20 % hold-out'),
              ('4 learners + ensemble', 'RF, XGBoost, CatBoost,\nDNN; unweighted mean'),
              ('Validation split', '10 % of training data: early\nstopping and thresholds')]),
            ('D', 'Validation and transfer', '3.2', OI['orange'],
             [('Random hold-out', 'AUC, CSI, F1, κ'),
              ('Spatial block CV', '50 km blocks, national\nthreshold, 5 km buffer'),
              ('Transferability', 'regimes withheld; area\nof applicability')]),
            ('E', 'Independent evidence', '3.3–3.5', OI['green'],
             [('Delivered maps', 'cell by cell at the 5.6 %\nbase rate; two thresholds'),
              ('Incident reports', '5 019 river-flood sites vs\nwind, snow and ice sites'),
              ('Exposure', 'buildings, residents and\nfacilities; reports per building')]),
            ('F', 'Interpretation', '3.6', OI['green'],
             [('SHAP', '4 learners × 5 samples;\nrank stability'),
              ('Frequency ratio', 'model-free, every factor'),
              ('Sensitivity', 'output resolution, encodings,\nclass ratio, Q500 target')]),
            ('G', 'National products', '3.6', OI['purple'],
             [('Susceptibility maps', 'probability and binary,\nall models, two thresholds'),
              ('Confidence layers', 'learner agreement; area-of-\napplicability mask'),
              ('Warning-unit statistics', 'flood-prone share and\nexposure for 26 units')])]
    import textwrap as tw
    fig = plt.figure(figsize=(W, 7.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    n = len(rows); top, gap = 99.5, 1.3
    h = (top - 0.5 - gap * (n - 1)) / n
    xs = [22.5, 48.6, 74.7]; bw = 24.8
    for i, (L, name, sec, c, steps) in enumerate(rows):
        y0 = top - (i + 1) * h - i * gap
        ax.add_patch(mpatches.Rectangle((0.3, y0), 20.5, h, fill=False, ec=c, lw=1.0))
        ax.add_patch(mpatches.Rectangle((0.3, y0), 1.1, h, color=c, lw=0))
        ax.text(2.6, y0 + h - 1.3, L, fontweight='bold', va='top', fontsize=P.LETTER_PT)
        ax.text(2.6, y0 + h / 2 - 0.3, tw.fill(name, 14), va='center', fontweight='bold', linespacing=1.1)
        ax.text(2.6, y0 + 1.1, 'Section ' + sec, va='bottom', color=P.INK2)
        for k, (hd, body) in enumerate(steps):
            x = xs[k]
            ax.add_patch(mpatches.Rectangle((x, y0), bw, h, fill=False, ec='#9a9a9a', lw=0.6))
            ax.text(x + bw / 2, y0 + h - 1.3, tw.fill(hd, 20), ha='center', va='top', fontweight='bold',
                    linespacing=1.1)
            ax.text(x + bw / 2, y0 + h * 0.40, tw.fill(body.replace('\n', ' '), 21), ha='center',
                    va='center', linespacing=1.15)
            if k < 2:
                ax.annotate('', (xs[k + 1] - 0.15, y0 + h / 2), (x + bw + 0.15, y0 + h / 2),
                            arrowprops=dict(arrowstyle='-|>', lw=0.7, color=P.INK2, mutation_scale=6))
        if i < n - 1:
            ax.annotate('', (10.5, y0 - gap + 0.05), (10.5, y0 - 0.05),
                        arrowprops=dict(arrowstyle='-|>', lw=0.7, color=P.INK2, mutation_scale=6))
    save(fig, 'Fig03_methodological_framework')


# ═════════════════════════════════════════════════════════════════════════════
# Fig. 10  national products
# ═════════════════════════════════════════════════════════════════════════════
def fig10maps(dec=16):
    def rd(path, how='nearest'):
        with rasterio.open(path) as ds:
            h, w = ds.height // dec, ds.width // dec
            a = ds.read(1, out_shape=(h, w), resampling=getattr(rasterio.enums.Resampling, how)).astype('float32')
            nd = ds.nodata
        a[a == nd] = np.nan
        m = np.isfinite(a); r = np.flatnonzero(m.any(1)); c = np.flatnonzero(m.any(0))
        return a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    pc = LinearSegmentedColormap.from_list('p', ['#f2f0f7', '#cbc9e2', '#9e9ac8', '#6a51a3', '#3f007d'])
    probs = {m: rd(PROB % m) for m in MODELS}
    binm = rd(BIN)
    agr = rd(os.path.join(A, 'overflag', 'agreement4_binary.tif'))
    st = pd.read_csv(os.path.join(A, 'overflag', 'agreement4.csv')).set_index('n_models')
    fig = plt.figure(figsize=(W, 5.5))
    big = fig.add_axes([0.0, 0.6, 0.62, 0.39])
    im = big.imshow(probs['Ensemble_mean'], cmap=pc, vmin=0, vmax=1, interpolation='nearest')
    big.axis('off'); P.letter(big, 'a', x=0.03, y=0.97)
    big.text(0.03, 0.93, 'Ensemble', transform=big.transAxes, va='top')
    for k, m in enumerate(LEARNERS):
        a = fig.add_axes([0.63 + (k % 2) * 0.185, 0.86 - (k // 2) * 0.14, 0.18, 0.11])
        a.imshow(probs[m], cmap=pc, vmin=0, vmax=1, interpolation='nearest'); a.axis('off')
        a.text(0.0, 1.0, ML[m], transform=a.transAxes, va='bottom')
    cax = fig.add_axes([0.66, 0.64, 0.3, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.outline.set_linewidth(0.4)
    cb.set_label('Susceptibility (probability)')
    b = fig.add_axes([0.0, 0.2, 0.48, 0.34])
    b.imshow(np.where(np.isfinite(binm), binm, np.nan), cmap=ListedColormap(['#ececec', '#3f007d']),
             vmin=0, vmax=1, interpolation='nearest'); b.axis('off')
    P.letter(b, 'b', x=0.03, y=1.0)
    b.legend(handles=[mpatches.Patch(color='#3f007d', label='Flood-prone (ensemble, 0.57)'),
                      mpatches.Patch(color='#ececec', label='Not flood-prone')],
             loc='upper left', bbox_to_anchor=(0.0, 0.02), ncol=1, handlelength=1.0)
    ac = ['#ececec', '#fdd49e', '#fc8d59', '#d7301f', '#7f0000']
    c = fig.add_axes([0.5, 0.2, 0.48, 0.34])
    c.imshow(agr, cmap=ListedColormap(ac), vmin=-0.5, vmax=4.5, interpolation='nearest'); c.axis('off')
    P.letter(c, 'c', x=0.03, y=1.0)
    lab = ['None (%.1f %%)' % (100 * st.share[0])] + ['%d (%.1f %%)' % (k, 100 * st.share[k]) for k in (1, 2, 3)] + \
          ['All 4 (%.1f %%)' % (100 * st.share[4])]
    c.legend(handles=[mpatches.Patch(color=ac[k], label=lab[k]) for k in range(5)],
             title='Learners flagging the cell', loc='upper left', bbox_to_anchor=(0.0, 0.02), ncol=2,
             handlelength=1.0, columnspacing=0.8, alignment='left')
    save(fig, 'Fig09_national_maps')

BUILD.update({'fig03': fig03, 'fig10maps': fig10maps})


def fig01():
    import _figstyle as S
    S.FIG_W = W
    f = _load('f10s', '10s_jem_final_figures.py')
    f.FIG_W = W; f.OUT_M = OUT_M; f.DPI = P.DPI
    f.save = lambda fig, path, dpi=P.DPI, **kw: P.save(fig, os.path.splitext(path)[0])
    plt.rcParams.update(P.RC)
    f.fig01()

BUILD['fig01'] = fig01

if __name__ == '__main__':
    os.makedirs(OUT_M, exist_ok=True); os.makedirs(OUT_S, exist_ok=True)
    for k in (sys.argv[1:] or BUILD):
        BUILD[k]()
