#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10f -- Methodological framework (Fig. 3 of the Natural Hazards version), greyscale.

Layout and drawing style follow the GRKHPR flowchart (GRKHPR_FSM/code/21_flowchart.py, after
the Aude flowchart): dark stage blocks on the left, grey content boxes with FontAwesome 4.7
glyphs, arrows through the gaps, a dashed rule line at the foot.  House style:
/home/arora/manuscripts/tools/pubstyle.py (Nimbus Sans, >= 8 pt at the 5.17 in \\linewidth).
Content follows Sections 2-3 of manuscript_nh.tex.

    python3 00_Scripts/10f_nh_flowchart.py  ->  Manuscript/NH/figures/main/Fig03_methodological_framework.{pdf,png}
"""
import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), '/home/arora/manuscripts/tools']  # bundled pubstyle.py first
import pubstyle as P
P.use()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'Manuscript', 'NH', 'figures', 'main', 'Fig03_methodological_framework')
FA = fm.FontProperties(fname='/usr/share/fonts/truetype/font-awesome/fontawesome-webfont.ttf')
ICON = {'data': '', 'dem': '', 'map': '', 'ref': '', 'inv': '',
        'sens': '', 'fac': '', 'sample': '', 'ml': '', 'val': '',
        'ind': '', 'rep': '', 'exp': '', 'shap': '', 'unc': '',
        'out': '', 'rule': ''}
INK, DARK, MID, EDGE = '#1A1A1A', '#3C3C3C', '#7A7A7A', '#595959'
FILL, LIGHT, WHITE, KEY = '#E6E6E6', '#F5F5F5', '#FFFFFF', '#CFCFCF'
TS, BS, SS = 8.8, 8.0, 8.3
LH, TH, PAD = BS * 1.27 / 72, TS * 1.45 / 72, 0.06

W, HMAX = P.W_FULL, 9.5
fig = plt.figure(figsize=(W, HMAX)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, HMAX); ax.axis('off')
R = fig.canvas.get_renderer()
XS, WS = 0.03, 0.80
X0, X1 = 0.92, W - 0.13
GAP, CG = 0.25, 0.10
WC = (X1 - X0 - CG) / 2; XC2 = X0 + WC + CG


def height(n):
    return 2 * PAD + TH + n * LH


def box(x, ytop, w, title, lines, icon=None, fill=FILL, edge=EDGE, lw=0.9, h=None):
    h = h or height(len(lines))
    ax.add_patch(FancyBboxPatch((x, ytop - h), w, h, boxstyle='round,pad=0,rounding_size=0.05',
                                fc=fill, ec=edge, lw=lw))
    ty = ytop - PAD - TH / 2
    t = ax.text(x + w / 2 + (0.08 if icon else 0), ty, title, ha='center', va='center', fontsize=TS,
                weight='bold', color=INK)
    if icon:
        bb = t.get_window_extent(renderer=R).transformed(ax.transData.inverted())
        ax.text(bb.x0 - 0.05, ty, ICON[icon], fontproperties=FA, fontsize=TS, ha='right', va='center', color=DARK)
    y0 = ytop - PAD - TH - (h - height(len(lines))) / 2
    for i, s in enumerate(lines):
        ax.text(x + w / 2, y0 - (i + 0.5) * LH, s, ha='center', va='center', fontsize=BS, color=INK)
    return ytop - h


def stage(ytop, ybot, num, label, icon):
    ax.add_patch(FancyBboxPatch((XS, ybot), WS, ytop - ybot, boxstyle='round,pad=0,rounding_size=0.05',
                                fc=DARK, ec=DARK, lw=0))
    yc, xc = (ytop + ybot) / 2, XS + WS / 2
    ax.text(xc - 0.06, yc + 0.10, ICON[icon], fontproperties=FA, fontsize=11, ha='right', va='center', color=WHITE)
    ax.text(xc + 0.02, yc + 0.10, str(num), ha='left', va='center', fontsize=SS + 1, weight='bold', color=WHITE)
    ax.text(xc, yc - 0.12, label, ha='center', va='center', fontsize=SS, weight='bold', color=WHITE,
            linespacing=1.05)


def arrow(p, q, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, lw=1.0, color=DARK, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def line(xs, ys, ls='-'):
    ax.plot(xs, ys, color=DARK, lw=1.0, ls=ls, solid_capstyle='butt')


# 1 data ------------------------------------------------------------------------------------------------
y_s1 = y = HMAX - 0.05
hd = height(4)
data = [('Terrain', ['12.5 m DEM,', '12 derivatives,', 'flow-path HAND', ''], 'dem'),
        ('Thematic', ['Soil, lithology,', 'hydrogeology,', 'land use, rainfall,', 'rivers, roads'], 'map'),
        ('Inventory', ['Frequent, rare and', 'extremely rare', 'flood zones;', '5.6 % of cells'], 'inv'),
        ('Independent', ['Civil-protection log', '2005–2026;', 'OSM buildings;', 'Census 2021 grid'], 'ref')]
FR = [0.92, 1.0, 1.0, 1.08]; DG = 0.07
DWS = [(X1 - X0 - 3 * DG) * r / sum(FR) for r in FR]; DX = [X0 + sum(DWS[:i]) + i * DG for i in range(4)]
for i, (t, ls_, ic) in enumerate(data):
    box(DX[i], y, DWS[i], t, ls_, ic, fill=LIGHT, h=hd)
y_data = y - hd
stage(y_s1, y_data, 1, 'Data', 'data')

# 2 factors ---------------------------------------------------------------------------------------------
y2t = y = y_data - GAP
WU = 1.42; WM = X1 - X0 - CG - WU
h2 = height(3)
b2 = box(X0, y, WM, 'Audit and screening', ['24 candidates; flow-path HAND, routed', 'flow accumulation, repaired codes;',
                                             'iterative VIF < 10 → 20 factors'], 'fac', h=h2)
box(X0 + WM + CG, y, WU, 'Samples', ['5 nested sets,', '50 000–500 000 per', 'class; 20 % hold-out'],
    'sample', fill=WHITE, edge=MID, h=h2)
stage(y2t, b2, 2, 'Factors', 'fac')
yb = y_data - GAP / 2
for i in range(3):
    line([DX[i] + DWS[i] / 2] * 2, [y_data, yb])
line([DX[0] + DWS[0] / 2, DX[2] + DWS[2] / 2], [yb, yb])
arrow((X0 + WM / 2, yb), (X0 + WM / 2, y2t))
y2 = b2

# 3 models ----------------------------------------------------------------------------------------------
y3t = y = y2 - GAP
h3 = height(3)
b3 = box(X0, y, WM, 'Four learners and ensemble', ['Random Forest, XGBoost, CatBoost,', 'DNN; unweighted mean;',
                                                    'early stopping on a 10 % split'], 'ml', fill=KEY, edge=DARK,
         lw=1.2, h=h3)
box(X0 + WM + CG, y, WU, 'Thresholds', ['Screening 0.57', '(CSI-optimal);', 'prevalence 0.885'], 'sens',
    fill=WHITE, edge=MID, h=h3)
arrow((X0 + WM / 2, y2), (X0 + WM / 2, y3t))
arrow((X0 + WM + CG + WU / 2, y2), (X0 + WM + CG + WU / 2, y3t))
stage(y3t, b3, 3, 'Models', 'ml')
y3 = b3

# 4 validation against the inventory ---------------------------------------------------------------------
y4t = y = y3 - GAP
V = [('Hold-out', ['Random 20 %;', 'AUC, CSI,', 'F1, κ']),
     ('Spatial transfer', ['50 km blocks, 5 km', 'buffer, regimes', 'withheld; AOA']),
     ('Delivered maps', ['Cell by cell at the', '5.6 % base rate;', '12.5–100 m'])]
VG = 0.07; VR = [0.86, 1.07, 1.07]
VWS = [(X1 - X0 - 2 * VG) * r / sum(VR) for r in VR]; VX = [X0 + sum(VWS[:i]) + i * VG for i in range(3)]
h4 = height(3)
for i, (t, ls_) in enumerate(V):
    box(VX[i], y, VWS[i], t, ls_, 'val', h=h4)
yv = y3 - GAP / 2
line([X0 + WM / 2] * 2, [y3, yv]); line([VX[0] + VWS[0] / 2, VX[2] + VWS[2] / 2], [yv, yv])
for i in range(3):
    arrow((VX[i] + VWS[i] / 2, yv), (VX[i] + VWS[i] / 2, y4t))
b4 = y - h4
stage(y4t, b4, 4, 'Validation', 'val')
y4 = b4

# 5 independent evidence ----------------------------------------------------------------------------------
y5t = y = y4 - GAP
h5 = height(2)
b5 = box(X0, y, WC, 'Incident reports', ['5 019 river-flood sites vs', 'wind, snow and ice sites'], 'rep', h=h5)
box(XC2, y, WC, 'Exposure', ['Buildings, residents, facilities;', 'reports per 1 000 buildings'], 'exp', h=h5)
yv2 = y4 - GAP / 2
line([VX[2] + VWS[2] / 2] * 2, [y4, yv2]); line([X0 + WC / 2, VX[2] + VWS[2] / 2], [yv2, yv2])
arrow((X0 + WC / 2, yv2), (X0 + WC / 2, y5t)); arrow((XC2 + WC / 2, yv2), (XC2 + WC / 2, y5t))
stage(y5t, b5, 5, 'Independent\nevidence', 'ind')
xr = X1 + 0.07
line([DX[3] + DWS[3], xr, xr], [y_s1 - hd / 2, y_s1 - hd / 2, y5t - h5 / 2], ls=(0, (3, 2)))
arrow((xr, y5t - h5 / 2), (X1, y5t - h5 / 2), ls=(0, (3, 2)))
y5 = b5

# 6 interpretation ---------------------------------------------------------------------------------------
y6t = y = y5 - GAP
h6 = height(2)
b6 = box(X0, y, WC, 'Drivers', ['SHAP, 4 learners × 5 samples;', 'model-free frequency ratios'], 'shap', h=h6)
box(XC2, y, WC, 'Robustness', ['Resolution, sampling design,', 'thresholds, comparison class'], 'unc', h=h6)
arrow((X0 + WC / 2, y5), (X0 + WC / 2, y6t)); arrow((XC2 + WC / 2, y5), (XC2 + WC / 2, y6t))
stage(y6t, b6, 6, 'Interpretation', 'shap')
y6 = b6

# outputs + rule ------------------------------------------------------------------------------------------
y7t = y = y6 - GAP
h7 = height(2)
b7 = box(X0, y, X1 - X0, 'National products', ['Probability and binary maps at two thresholds; learner agreement;',
                                               'area-of-applicability mask; warning-unit statistics and exposure'],
         'out', fill=WHITE, edge=DARK, lw=1.2, h=h7)
arrow((X0 + WC / 2, y6), (X0 + WC / 2, y7t)); arrow((XC2 + WC / 2, y6), (XC2 + WC / 2, y7t))
ax.text(XS + WS / 2, y7t - h7 / 2, 'Outputs', ha='center', va='center', fontsize=SS, weight='bold', color=DARK)
y = b7 - 0.15; hr = 2 * PAD + TH
ax.add_patch(FancyBboxPatch((X0, y - hr), X1 - X0, hr, boxstyle='round,pad=0,rounding_size=0.05', fc=WHITE,
                            ec=DARK, lw=0.9, ls=(0, (3, 2))))
t = ax.text((X0 + X1) / 2 + 0.08, y - hr / 2, 'Thresholds from training data only; independent data never used in training',
            ha='center', va='center', fontsize=BS, style='italic', color=INK)
bb = t.get_window_extent(renderer=R).transformed(ax.transData.inverted())
ax.text(bb.x0 - 0.05, y - hr / 2, ICON['rule'], fontproperties=FA, fontsize=TS, ha='right', va='center', color=DARK)
ax.text(XS + WS / 2, y - hr / 2, 'Rule', ha='center', va='center', fontsize=SS, weight='bold', color=DARK)

ybot = y - hr - 0.04
ax.set_ylim(ybot, HMAX); fig.set_size_inches(W, HMAX - ybot)
P.save(fig, OUT)
print('%.2f x %.2f in -> %s' % (W, HMAX - ybot, OUT))
