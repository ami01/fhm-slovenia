#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared display conventions for the manuscript figures.

Figure text has to speak the manuscript's own vocabulary.  Table~\\ref{tab:factors}
names the twenty predictors, so a figure may not fall back on the raster column
names (`Soil_Type`, `Valley_Dep`, `Hydro_Soil`); `Ensemble_mean` is a filename,
not a model; and the text writes Cohen's kappa as a symbol, not as "Kappa".
Every main-text figure imports these maps so the same object is named the same
way in the figure, the caption and the table.

FIG_W is the real elsarticle[preprint] \\linewidth (390 pt = 5.40 in).  Authoring
at that width is what keeps a stated 7 pt label a 7 pt label on the page.
"""

FIG_W, DPI = 5.40, 400

MODELS = ['RF', 'XGBoost', 'CatBoost', 'DNN', 'Ensemble_mean']
CV_MODELS = ['RF', 'XGBoost', 'CatBoost', 'DNN']

COLORS = {'RF': '#2196F3', 'XGBoost': '#FF5722', 'CatBoost': '#4CAF50',
          'DNN': '#FF9800', 'Ensemble_mean': '#9C27B0'}

# Model names as the manuscript's tables write them.
MODEL_LABEL = {'RF': 'RF', 'XGBoost': 'XGBoost', 'CatBoost': 'CatBoost',
               'DNN': 'DNN', 'Ensemble_mean': 'Ensemble mean'}

# Metric names as the manuscript's text writes them.
METRIC_LABEL = {'AUC': '$AUC$', 'CSI': '$CSI$', 'F1': '$F1$',
                'Kappa': r'$\kappa$', 'Avg_Prec': '$AUC$-PR'}

# Predictor names as Table 2 writes them.
FEATURE_LABEL = {
    'HAND': 'HAND', 'Elevation': 'Elevation', 'TRI': 'TRI', 'TWI': 'TWI',
    'SPI': 'SPI', 'Aspect': 'Aspect', 'Lithology': 'Lithology',
    'Soil_Type': 'Soil type',
    'Hydro_Soil': 'Hydrogeological soil',
    'Rain_P90': 'Rainfall P90',
    'Valley_Dep': 'Valley depth',
    'Dist_River': 'Distance to river',
    'Dist_Road': 'Distance to road',
    'River_Den': 'River density',
    'Drain_Den': 'Drainage density',
    'Flow_Acc': 'Flow accumulation',
    'LS_Factor': 'LS factor',
    'Plan_Curv': 'Plan curvature',
    'Prof_Curv': 'Profile curvature',
    'LULC': 'Land use',
}

# Abbreviated forms for the four-panel layouts, where a full name would either
# be thinned out by matplotlib or collide with the neighbouring panel.
FEATURE_LABEL_SHORT = dict(FEATURE_LABEL, **{
    'Hydro_Soil': 'Hydrogeol. soil',
    'Dist_River': 'Dist. to river',
    'Dist_Road': 'Dist. to road',
    'Flow_Acc': 'Flow accum.',
    'Plan_Curv': 'Plan curv.',
    'Prof_Curv': 'Profile curv.',
    'Drain_Den': 'Drainage dens.',
})

RCPARAMS = {
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5,
    'figure.titlesize': 9, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2,
    'savefig.dpi': DPI, 'figure.dpi': DPI,
}


def model(name):
    return MODEL_LABEL.get(name, name)


def metric(name):
    return METRIC_LABEL.get(name, name)


def feature(name, short=False):
    return (FEATURE_LABEL_SHORT if short else FEATURE_LABEL).get(name, name)


def features(names, short=False):
    return [feature(n, short) for n in names]


def panel(ax, letter, text, size=7.5, loc='left'):
    """Panel title in the one idiom used across the figure set: '(a) text'."""
    ax.set_title('(%s) %s' % (letter, text), fontsize=size,
                 fontweight='bold', loc=loc)
