"""
10z — Figures revised for the Journal of Hydrology package (2026-11-04), written straight into Manuscript/JHydrol/figures.
Reuses the existing builders and changes only what the pre-submission check asked for:
  main  Fig02_conditioning_factors      10p with the corrected predictor stack (01_Input_Features_v2) and SPI on a log scale
        Fig03_methodological_framework  10y bands, with the output-resolution test in the sensitivity box
        Fig10_operating_curve           09m plot redrawn from 09_Analysis/operating_curve/curve.csv; panel letters instead of
                                        titles, labels placed next to their points
  supp  FigS26_correlation_heatmap      10s heatmap with the nominal factors (soil, lithology, hydrogeology, land use) blanked
        FigS28_lulc_encoding_study      10s box plots with plain variant names
    python 00_Scripts/10z_jhydrol_figures.py [fig02 fig03 fig10 s26 s28]
"""
import importlib.util, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, 'Manuscript', 'JHydrol', 'figures')
OUT_M, OUT_S = os.path.join(PKG, 'main'), os.path.join(PKG, 'supplementary')


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def fig02():
    # 10p labels every log-scaled panel 'log10 cells'; keep each factor's own unit instead (SPI is an index)
    src = open(os.path.join(HERE, '10p_conditioning_factor_maps.py')).read()
    src = src.replace("unit = 'log$_{10}$ cells'", "unit = 'log$_{10}$ ' + unit").replace("if __name__ == '__main__':", 'if False:')
    m = {'__file__': os.path.join(HERE, '10p_conditioning_factor_maps.py'), '__name__': 'f10p'}
    exec(compile(src, '10p_conditioning_factor_maps.py', 'exec'), m)
    m['FEAT'] = os.path.join(ROOT, '01_Input_Features_v2')
    m['OUT'] = OUT_M
    m['FACTORS'] = [f if f[0] != 'spi' else ('spi', 'SPI', 'index', 'Purples', 'log') for f in m['FACTORS']]
    m['main']()
    print('  Fig02 ->', OUT_M)


def fig03():
    f = load('f10s', '10s_jem_final_figures.py')
    y = open(os.path.join(HERE, '10y_fig03_v2.py')).read()
    bands = y[y.index('f.BANDS = ['):y.index('REFS = ')]
    ns = {'f': f}; exec(bands, ns)
    f.BANDS = [b if b[0] != 'F' else (b[0], b[1], b[2], b[3], b[4], [
        ('SHAP, 20 attributions', 'four learners × five samples; rank stability'),
        ('Frequency ratio', 'model-free, every bin of every factor'),
        ('Sensitivity tests', 'output resolution, land-use ablation, encodings, class ratio, Q500 target')]) for b in f.BANDS]
    refs = {'A': '§2.1–2.4', 'B': '§2.3', 'C': '§3.1', 'D': '§3.2', 'E': '§3.3–3.4', 'F': '§3.5; Suppl.', 'G': '§3.5'}
    f.fig03(refs=refs, out_dir=OUT_M, stem='Fig03_methodological_framework')


def fig10():
    C = pd.read_csv(os.path.join(ROOT, '09_Analysis', 'operating_curve', 'curve.csv'))
    INK, INK2, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    cols = {'balanced sampling (adopted)': '#2a78d6', 'hard-negative sampling (sensitivity test)': '#eb6834'}
    for label, g in C.groupby('set', sort=False):
        axs[0].plot(g.threshold, g.CSI, color=cols[label], lw=1.8, label=f'{label}: CSI vs inventory')
        axs[0].plot(g.threshold, g.reports_flagged, color=cols[label], lw=1.2, ls='--', label=f'{label}: independent reports flagged')
        axs[1].plot(g.reports_flagged, g.CSI, color=cols[label], lw=1.8, label=label)
        if label.startswith('balanced'):
            for t, name, off in ((0.57, 'screening product (t = 0.57)', (8, 8)), (0.885, 'area estimate (t = 0.885)', (34, 10))):
                r = g[np.isclose(g.threshold, t)].iloc[0]
                axs[1].plot(r.reports_flagged, r.CSI, 'o', ms=5, mfc=cols[label], mec=SURF, zorder=5)
                axs[1].annotate(name, (r.reports_flagged, r.CSI), xytext=off, textcoords='offset points', fontsize=6, color=INK,
                                arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6, shrinkA=0, shrinkB=3))
                axs[0].axvline(t, color=INK2, lw=0.6, ls=':')
    axs[0].set_xlabel('threshold on ensemble probability'); axs[0].set_ylabel('score')
    axs[0].legend(fontsize=5.4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
    axs[1].set_xlabel('independent flood reports flagged (outside inventory)')
    axs[1].set_ylabel('CSI vs inventory (true base rate)')
    axs[1].legend(fontsize=5.8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    for a, k in zip(axs, 'ab'):
        a.grid(color='#e6e5e0', lw=0.5); [a.spines[s].set_visible(False) for s in ('top', 'right')]
        a.text(0.0, 1.03, f'({k})', transform=a.transAxes, fontsize=7.5, fontweight='bold', va='bottom')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_M, 'Fig10_operating_curve.png'), dpi=300, bbox_inches='tight')
    plt.close(fig); print('  Fig10 ->', OUT_M)


def s26():
    import seaborn as sns
    f = load('f10s', '10s_jem_final_figures.py')
    c = pd.read_csv(os.path.join(ROOT, '02_Collinearity', 'correlation_final.csv'), index_col=0)
    nominal = ['Pedoloska_grouped', 'lito_poly_250_d96_grouped', 'Hgk_grouped', 'LULC']
    lab = [f.S.feature(f.SHORT.get(k, k), short=True) for k in c.index]
    nom = np.array([k in nominal for k in c.index])
    mask = np.triu(np.ones_like(c, bool), 1) | nom[:, None] | nom[None, :]
    c.index = lab; c.columns = lab
    fig, ax = plt.subplots(figsize=(f.SUP_W, f.SUP_W * 0.9), layout='constrained')
    sns.heatmap(c, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, vmin=-1, vmax=1, linewidths=0.4,
                linecolor='white', annot_kws={'size': 5.6}, ax=ax, square=True, cbar_kws={'shrink': 0.6, 'label': 'Pearson $r$'})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=6.8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6.8)
    f.save(fig, os.path.join(OUT_S, 'FigS26_correlation_heatmap.png'), dpi=f.SUP_DPI)


def s28():
    f = load('f10s', '10s_jem_final_figures.py')
    df = pd.read_csv(os.path.join(ROOT, '05_Results', 'lulc_encoding_study.csv'))
    order = ['baseline19', 'ordinal20', 'onehot', 'fractions']
    names = ['without\nland use', 'integer\ncodes', 'one-hot', 'class\nfractions']
    colors = ['#9E9E9E', '#D32F2F', '#2196F3', '#4CAF50']
    base = df[df.variant == 'baseline19']
    fig, axes = plt.subplots(2, 2, figsize=(f.SUP_W, 4.8), layout='constrained')
    for k, (ax, m) in enumerate(zip(axes.flat, ['AUC', 'CSI', 'F1', 'Kappa'])):
        bp = ax.boxplot([df[df.variant == v][m].values for v in order], tick_labels=names, patch_artist=True, widths=0.55)
        for p_, c in zip(bp['boxes'], colors):
            p_.set_facecolor(c); p_.set_alpha(0.55)
        ax.axhline(base[m].mean(), color='#9E9E9E', ls='--', lw=0.9)
        ax.grid(alpha=0.3, axis='y'); ax.tick_params(labelsize=6.5)
        ax.set_ylabel(f.S.metric(m))
        f.plabel(ax, 'abcd'[k])
    fig.legend(handles=[mlines.Line2D([], [], color='#9E9E9E', ls='--', lw=0.9, label='ten-seed mean without land use')],
               loc='outside lower center', fontsize=6.8, frameon=False)
    f.save(fig, os.path.join(OUT_S, 'FigS28_lulc_encoding_study.png'), dpi=f.SUP_DPI)


BUILD = {'fig02': fig02, 'fig03': fig03, 'fig10': fig10, 's26': s26, 's28': s28}
if __name__ == '__main__':
    for k in sys.argv[1:] or list(BUILD):
        print('[%s]' % k, flush=True); BUILD[k]()
