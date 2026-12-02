#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10p -- One plate showing all twenty retained conditioning factors.

The manuscript names the predictor set in a table and then never shows it, so a
reader has no way to see that (say) HAND and valley depth are not the same
surface, or how little of the country the high-SPI class occupies.  This renders
the twenty factors that survive VIF screening as a single 4 x 5 plate at the
elsarticle text width.

Design constraints that shaped it:
  * Every panel carries its own colour bar, because the factors share no common
    unit -- metres, degrees, mm, dimensionless indices and class codes all
    appear.  A single shared bar would be meaningless.
  * Bars are labelled at 6 pt with two ticks (the robust 2nd and 98th
    percentiles), which is the smallest that stays legible at 5.40 in and the
    largest that fits under a 1.25 in panel.
  * Continuous factors are scaled to their 2-98 percentile range: flow
    accumulation, SPI and the distance factors are heavy-tailed, and a min-max
    stretch renders them as a uniform field with three bright pixels.  Flow
    accumulation additionally goes on a log scale.
  * The four categorical factors are drawn with a discrete qualitative map and
    labelled by class count; their class meanings are in Table 2 and the
    supplementary material, not repeatable in a 1.25 in panel.
  * Panels run alphabetically, matching the two conditioning-factor tables.
  * No figure heading: the caption already says what the plate shows, and
    repeating it inside the image wastes a line of the float's height.

Input   01_Input_Features/*.tif (12.5 m, EPSG:3794), the twenty names listed in
        02_Collinearity/selected_features.txt
Output  Manuscript/figures/main/Fig02_conditioning_factors.png

Runtime is dominated by twenty decimated reads of ~600 MB rasters (~4 min).
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, rasterio
from rasterio.enums import Resampling
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _figstyle as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, '01_Input_Features')
OUT = os.path.join(ROOT, 'Manuscript', 'figures', 'main')
FIG_W, DPI, DEC = S.FIG_W, S.DPI, 32

# (file stem, display name, unit, colour map, kind)
#   kind: 'lin' | 'log' | 'div' | 'cat'
FACTORS = [
    # Alphabetical, matching Table 2 and Table 3 of the manuscript, so a factor
    # occupies the same position in the figure as in the tables.
    ('aspect',                                 'Aspect',               'deg',           'twilight', 'lin'),
    ('Distance_to_River',                      'Distance to river',    'm',             'GnBu',     'lin'),
    ('Distance_to_Road',                       'Distance to road',     'm',             'OrRd',     'lin'),
    ('drainage_density',                       'Drainage density',     'km km$^{-2}$',  'GnBu',     'lin'),
    ('elevation',                              'Elevation',            'm a.s.l.',      'terrain',  'lin'),
    ('flow_accumulation',                      'Flow accumulation',    'cells',         'Blues',    'log'),
    ('hand',                                   'HAND',                 'm',             'YlGnBu',   'lin'),
    ('Hgk_grouped',                            'Hydrogeological soil', '10 classes',    'tab10',    'cat'),
    ('LULC',                                   'Land use',             '7 classes',     'Set2',     'cat'),
    ('lito_poly_250_d96_grouped',              'Lithology',            '12 classes',    'tab20',    'cat'),
    ('ls_factor',                              'LS factor',            'index',         'magma',    'lin'),
    ('plan_curvature',                         'Plan curvature',       'm$^{-1}$',      'RdBu_r',   'div'),
    ('profile_curvature',                      'Profile curvature',    'm$^{-1}$',      'RdBu_r',   'div'),
    ('slovenia_annual_max_daily_p90_3794_12m5', 'Rainfall P90',        'mm',            'YlGnBu',   'lin'),
    ('River_Density',                          'River density',        'km km$^{-2}$',  'GnBu',     'lin'),
    ('Pedoloska_grouped',                      'Soil type',            '13 classes',    'tab20',    'cat'),
    ('spi',                                    'SPI',                  'index',         'Purples',  'lin'),
    ('tri',                                    'TRI',                  'index',         'magma',    'lin'),
    ('twi',                                    'TWI',                  'index',         'Blues',    'lin'),
    ('valley_depth',                           'Valley depth',         'm',             'YlGnBu',   'lin'),
]


def load(stem, categorical=False):
    """Decimated read.  A plain decimated read subsamples -- it keeps one cell in
    every DEC x DEC block -- which turns a continuous surface into salt-and-pepper
    at this reduction.  Continuous factors are averaged instead; class rasters
    must stay on nearest, since the mean of two class codes is a third class."""
    with rasterio.open(os.path.join(FEAT, stem + '.tif')) as ds:
        h, w = ds.height // DEC, ds.width // DEC
        a = ds.read(1, out_shape=(h, w),
                    resampling=Resampling.nearest if categorical
                    else Resampling.average).astype(np.float32)
        nd = ds.nodata
    if nd is not None:
        a[a == nd] = np.nan
    a[a < -1e30] = np.nan
    m = np.isfinite(a)
    if m.any():                      # trim the NoData margin around the country
        r = np.flatnonzero(m.any(axis=1)); c = np.flatnonzero(m.any(axis=0))
        a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    return a


def main():
    ncol, nrow = 4, 5
    fig, axes = plt.subplots(nrow, ncol, figsize=(FIG_W, 7.30), layout='constrained')
    for k, (stem, name, unit, cmap, kind) in enumerate(FACTORS):
        ax = axes.flat[k]
        a = load(stem, categorical=(kind == 'cat'))
        fin = a[np.isfinite(a)]
        if kind == 'cat':
            lo, hi = np.nanmin(a), np.nanmax(a)
            n = int(hi - lo + 1)
            base = plt.get_cmap(cmap)
            cols = [base(i % base.N) for i in range(n)]
            im = ax.imshow(a, cmap=ListedColormap(cols),
                           norm=BoundaryNorm(np.arange(lo - 0.5, hi + 1.5), n),
                           interpolation='nearest')
            ticks = []          # class codes are arbitrary; the count is the label
        else:
            if kind == 'log':
                a = np.log10(np.clip(a, 1, None))
                fin = a[np.isfinite(a)]
                unit = 'log$_{10}$ cells'
            if kind == 'div':
                v = np.nanpercentile(np.abs(fin), 98)
                vmin, vmax = -v, v
            elif kind == 'log':
                # the channel network lives in the extreme upper tail, so a 98th
                # percentile cut renders the whole country as one flat colour
                vmin, vmax = np.nanpercentile(fin, [2, 99.9])
            else:
                vmin, vmax = np.nanpercentile(fin, [2, 98])
            if vmin == vmax:
                vmax = vmin + 1e-6
            im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
            ticks = [vmin, vmax]
        ax.set_title(name, fontsize=6.8, fontweight='bold', pad=1.5)
        ax.axis('off')
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.052,
                          pad=0.015, aspect=17, ticks=ticks)
        cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
        if ticks:
            span = abs(ticks[1] - ticks[0])
            fmt = '%.0f' if span >= 10 else ('%.1f' if span >= 1 else '%.2g')
            cb.ax.set_xticklabels([fmt % t for t in ticks])
        cb.set_label(unit, fontsize=6, labelpad=1)
        cb.outline.set_linewidth(0.4)
        print('  %-42s %s' % (name, kind), flush=True)
        del a, fin
    p = os.path.join(OUT, 'Fig02_conditioning_factors.png')
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print('wrote %s' % p, flush=True)


if __name__ == '__main__':
    main()
