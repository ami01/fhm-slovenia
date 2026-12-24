#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10zf -- Earth Systems and Environment figures of the report test (2026-12-23).

Redrawn after the comparison class was limited to sites outside the inventory, like the flood
sites (stages 09i, 09j, 09m, 09o).  Every number is read from 09_Analysis; none is typed in.
  main/Fig07_incident_validation   (a) frequency ratio by decile of the land outside the inventory,
                                   (b) AUC by model, (c) map against HAND alone in each regime
  main/Fig10_operating_curve       threshold choice, with the 50 m tolerance in (a)
  main/Fig_robustness              headline numbers under other analytical choices
  supplementary/FigS03_resolution  output resolution

    conda run -n rapids_env python3 00_Scripts/10zf_ese_report_figures.py [names ...]
Uses the style and constants of 10h_nh_house_figures.py; the NH figures are not touched.
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('f10h', os.path.join(HERE, '10h_nh_house_figures.py'))
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
P, plt, mlines, matplotlib = h.P, h.plt, h.mlines, h.matplotlib
OI, MODELS, MC, ML, MK, W, A = h.OI, h.MODELS, h.MC, h.ML, h.MK, h.W, h.A
FixedLocator = h.FixedLocator
OUT = os.path.join(h.ROOT, 'Manuscript', 'ESE', 'figures')
I = os.path.join(A, 'incident_baselines')
rd = lambda *p: pd.read_csv(os.path.join(A, *p))
GREY = P.OI['grey']


def save(fig, name, supp=False):
    d = os.path.join(OUT, 'supplementary' if supp else 'main'); os.makedirs(d, exist_ok=True)
    P.save(fig, os.path.join(d, name)); print('wrote', name)


h.save = save


def incidents():
    fr, ci, rg = rd('incident_reports', 'fr_by_decile.csv'), rd('incident_baselines', 'auc_ci.csv').set_index('model'), rd('incident_baselines', 'regimes.csv')
    fig = plt.figure(figsize=(W, 4.75))
    a = fig.add_axes([0.105, 0.62, 0.40, 0.34])
    for col, lab, c, mk in [('riverine_outside_inventory', 'River-flood sites, all dates', OI['blue'], 'o'),
                            ('riverine_aug2023_outside_inventory', 'River-flood sites, August 2023', OI['vermillion'], 's'),
                            ('control_outside_inventory', 'Wind, snow and ice sites', GREY, '^')]:
        a.plot(fr.decile, fr[col], '-' + mk, color=c, ms=3.5, lw=1.0, label=lab)
    a.axhline(1, color=P.INK2, lw=0.6, ls=(0, (3, 2)))
    a.set_yscale('log'); h.logticks(a, 'y', (0.01, 0.1, 1, 10)); a.set_ylim(0.004, 14)
    a.set_xticks(range(1, 11)); a.set_xlabel('Ensemble probability decile'); a.set_ylabel('Frequency ratio')
    P.letter(a, 'a')
    a = fig.add_axes([0.74, 0.62, 0.24, 0.34])
    y = np.arange(len(MODELS))[::-1]
    for yy, m in zip(y, MODELS):
        r = ci.loc[m]
        a.errorbar(r.AUC, yy + 0.13, xerr=[[r.AUC - r.CI_lo], [r.CI_hi - r.AUC]], fmt='o', ms=4, color=OI['blue'], elinewidth=0.8)
        a.errorbar(r.AUC_aug2023, yy - 0.13, xerr=[[r.AUC_aug2023 - r.CI_lo_aug], [r.CI_hi_aug - r.AUC_aug2023]], fmt='s', ms=4,
                   color=OI['vermillion'], elinewidth=0.8)
    a.set_yticks(y); a.set_yticklabels([ML[m] for m in MODELS]); a.tick_params(axis='y', length=0)
    a.set_xlim(0.725, 0.835); a.xaxis.set_major_locator(FixedLocator([0.74, 0.78, 0.82])); a.set_xlabel('AUC vs comparison sites', x=0.40)
    a.spines['left'].set_visible(False); P.letter(a, 'b', x=-0.62)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.515),
               columnspacing=1.2, handletextpad=0.4)
    # (c) regimes, ordered by the gain over HAND
    a = fig.add_axes([0.33, 0.12, 0.50, 0.29])
    nm = {'sub-Pannonian': 'Sub-Pannonian', 'sub-Mediterranean': 'Sub-Mediterranean', 'central basins': 'Central basins'}
    rg = rg.sort_values('gain').reset_index(drop=True)
    for yy, r in rg.iterrows():
        a.plot([r.AUC_HAND, r.AUC], [yy, yy], color=P.OI['light'], lw=2.0, zorder=1)
        a.plot(r.AUC_HAND, yy, 'o', ms=5, mfc='white', mec=GREY, mew=1.0, zorder=2)
        a.plot(r.AUC, yy, 'o', ms=5, color=OI['blue'], zorder=3)
        a.text(1.02, yy, ('+%.2f' % r.gain), transform=a.get_yaxis_transform(), va='center', ha='left')
    a.text(1.02, len(rg) - 0.35, 'Gain', transform=a.get_yaxis_transform(), va='bottom', ha='left', color=P.INK2)
    a.set_yticks(range(len(rg)))
    a.set_yticklabels(['%s (%s)' % (nm.get(r.regime, r.regime), f'{int(r.n_flood):,}'.replace(',', ' ')) for _, r in rg.iterrows()])
    a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False)
    a.set_ylim(-0.5, len(rg) - 0.4); a.set_xlim(0.62, 0.80); a.set_xlabel('AUC vs comparison sites of the same regime')
    a.legend(handles=[mlines.Line2D([], [], ls='', marker='o', mfc='white', mec=GREY, label='HAND alone'),
                      mlines.Line2D([], [], ls='', marker='o', color=OI['blue'], label='Ensemble map')],
             loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, columnspacing=1.2, handletextpad=0.1)
    P.letter(a, 'c', x=-0.62, y=1.04)
    save(fig, 'Fig07_incident_validation')


def operating():
    C = rd('operating_curve', 'curve.csv')
    sets = [('balanced sampling (adopted)', OI['blue'], 'Balanced sampling (adopted)'),
            ('hard-negative sampling (sensitivity test)', OI['vermillion'], 'Low-terrain non-flood sampling')]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.85), gridspec_kw=dict(wspace=0.35, left=0.09, right=0.98, top=0.94, bottom=0.36))
    a = axs[0]
    for key, c, lab in sets:
        g = C[C.set == key]
        a.plot(g.threshold, g.CSI, '-', color=c, lw=1.2); a.plot(g.threshold, g.reports_flagged, '--', color=c, lw=1.0)
        if c == OI['blue']:
            a.plot(g.threshold, g.reports_flagged50, ':', color=c, lw=1.3)
    for t in (0.57, 0.885):
        a.axvline(t, color=P.INK2, lw=0.5)
        a.text(t, 1.01, '%g' % t, transform=a.get_xaxis_transform(), ha='center', va='bottom')
    a.set_xlabel('Threshold on ensemble probability'); a.set_ylabel('CSI, or share of reports flagged')
    a.set_ylim(0, 0.98); P.letter(a, 'a', y=1.04)
    a = axs[1]
    for key, c, lab in sets:
        g = C[C.set == key]; a.plot(g.reports_flagged, g.CSI, '-', color=c, lw=1.2)
    g = C[C.set == sets[0][0]].set_index('threshold')
    for t, lab, off in ((0.57, 'Screening map', (8, 6)), (0.885, 'Area estimate', (8, 4))):
        row = g.iloc[np.argmin(np.abs(g.index.values - t))]
        a.plot(row.reports_flagged, row.CSI, 'o', ms=4.5, color=OI['blue'], mec='white', mew=0.6, zorder=4)
        a.annotate(lab, (row.reports_flagged, row.CSI), xytext=off, textcoords='offset points')
    a.set_xlabel('Share of independent reports flagged'); a.set_ylabel('CSI against inventory'); P.letter(a, 'b', y=1.04)
    fig.legend(handles=[mlines.Line2D([], [], color=OI['blue'], label=sets[0][2]), mlines.Line2D([], [], color=OI['vermillion'], label=sets[1][2]),
                        mlines.Line2D([], [], color='k', label='CSI against inventory'),
                        mlines.Line2D([], [], color='k', ls='--', label='Reports flagged (a)'),
                        mlines.Line2D([], [], color='k', ls=':', label='Reports flagged within 50 m (a)')],
               loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2)
    save(fig, 'Fig10_operating_curve')


def robustness():
    """10h builder with its typed-in panel values replaced by the tables they came from."""
    src = open(os.path.join(HERE, '10h_nh_house_figures.py')).read()
    src = src[src.index('def robustness():'):src.index('# Supplementary charts')]
    i, j = src.index("    rp = [("), src.index("    fig = plt.figure(figsize=(W, 6.3))")
    ci = rd('incident_baselines', 'auc_ci.csv').set_index('model').loc['Ensemble_mean']
    eb = rd('incident_baselines', 'elevation_bands.csv').set_index('band').AUC_ensemble
    ds = rd('incident_baselines', 'distance.csv').set_index('beyond_m'); bl = rd('incident_baselines', 'baselines.csv').set_index('predictor').AUC
    n = lambda v: f'{int(v):,}'.replace(',', ' ')
    rp = [('All dates (5 019 sites)', ci.AUC, ci.CI_lo, ci.CI_hi), ('August 2023 only', ci.AUC_aug2023, ci.CI_lo_aug, ci.CI_hi_aug),
          ('Other dates only', ci.AUC_other_dates, None, None),
          ('> 200 m from inventory (%s)' % n(ds.n_flood[200]), ds.AUC[200], None, None),
          ('Comparison matched by elevation', eb['elevation-matched (comparison reweighted)'], None, None),
          ('Wind sites only', eb['vs Močan veter only'], None, None), ('Snow sites only', eb['vs Visok sneg only'], None, None),
          ('Ice sites only', eb['vs Žled only'], None, None), ('HAND alone, no model', bl['HAND (−)'], None, None)]
    src = src[:i] + "    rp = RP\n" + src[j:]
    for a, b in (("height_ratios=[4.6, 6, 8]", "height_ratios=[4.6, 6, 9]"), ("figsize=(W, 6.3)", "figsize=(W, 6.25)"),
                 ("a.set_xlim(0.66, 0.84); a.xaxis.set_major_locator(FixedLocator([0.68, 0.72, 0.76, 0.80, 0.84]))",
                  "a.set_xlim(0.69, 0.86); a.xaxis.set_major_locator(FixedLocator([0.70, 0.74, 0.78, 0.82, 0.86]))"),
                 ("            a.text(max(v, hi or v) + 0.004, yi, '%.3f' % v, va='center', ha='left',",
                  "            a.text(max(v, hi or v) + 0.004 if v > ref else v - 0.004, yi, '%.3f' % v, va='center', ha='left' if v > ref else 'right',")):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    ns = dict(vars(h)); ns['RP'] = rp; exec(src, ns); ns['robustness']()


BUILD = dict(incidents=incidents, operating=operating, robustness=robustness, resolution=h.s_resolution)
if __name__ == '__main__':
    for k in (sys.argv[1:] or BUILD):
        BUILD[k]()
