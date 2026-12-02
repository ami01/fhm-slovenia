"""
House style for journal figures (all manuscripts under /home/arora/manuscripts).

Why: matplotlib's defaults (DejaVu Sans, 10 pt, tab10/Material colours, mathtext
italics in a different face, bold descriptive panel titles, '10^1' log ticks, alpha-0.3
grids on every axis) are recognisable at a glance, and two journals desk-rejected
papers drawn that way in November 2026.  Springer, Elsevier and Wiley all ask for
Helvetica/Arial lettering of 8-12 pt at final size, consistent across figures.

Usage (new scripts):
    import sys; sys.path.insert(0, '/home/arora/manuscripts/tools')
    import pubstyle as P
    P.use()                         # rcParams, fonts, palette
    fig, ax = plt.subplots(figsize=(P.W_FULL, 3))
    P.letter(ax, 'a')               # bold lower-case panel letter, top left
    P.save(fig, 'out/Fig_x')        # writes .pdf (vector) and .png (600 dpi)

Legacy scripts with hard-coded sizes and fonts:
    P.use(enforce=True)             # also clamps every text to >= MIN_PT and forces the face

Widths: W_FULL is the Springer sn-jnl referee \\linewidth (372 pt = 5.17 in); a figure
drawn at that width at 8-9 pt prints at ~10-11 pt on the 174 mm final page.  Elsevier
preprint \\linewidth is 5.40 in (W_ELS).
"""
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = 'Nimbus Sans'            # Helvetica metric clone (URW, GPL/AFPL), installed system-wide
FALLBACK = ['Nimbus Sans', 'Liberation Sans', 'Arial', 'Helvetica']
BASE_PT, SMALL_PT, MIN_PT, LETTER_PT = 8.5, 8.0, 8.0, 9.5
W_FULL, W_HALF, W_ELS = 5.17, 2.50, 5.40
DPI = 600

# Okabe & Ito (2008) colour-blind-safe palette; black for the reference/ensemble series.
OI = {'black': '#000000', 'orange': '#E69F00', 'sky': '#56B4E9', 'green': '#009E73',
      'yellow': '#F0E442', 'blue': '#0072B2', 'vermillion': '#D55E00', 'purple': '#CC79A7',
      'grey': '#8C8C8C', 'light': '#D9D9D9'}
CYCLE = [OI[k] for k in ('blue', 'vermillion', 'green', 'purple', 'orange', 'sky', 'black')]
INK, INK2 = '#1a1a1a', '#555555'

RC = {
    'font.family': 'sans-serif', 'font.sans-serif': FALLBACK,
    'font.size': BASE_PT, 'axes.titlesize': BASE_PT, 'axes.labelsize': BASE_PT,
    'xtick.labelsize': SMALL_PT, 'ytick.labelsize': SMALL_PT, 'legend.fontsize': SMALL_PT,
    'legend.title_fontsize': SMALL_PT, 'figure.titlesize': BASE_PT,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
    'mathtext.bf': FONT + ':bold', 'mathtext.sf': FONT, 'mathtext.default': 'regular',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'axes.grid': False, 'axes.prop_cycle': matplotlib.cycler(color=CYCLE),
    'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
    'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.borderaxespad': 0.3,
    'lines.linewidth': 1.1, 'lines.markersize': 4, 'patch.linewidth': 0.5,
    'axes.formatter.use_mathtext': False, 'axes.unicode_minus': True,
    'savefig.dpi': DPI, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'image.cmap': 'cividis',
}


def _ensure_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    if FONT not in names:
        for p in font_manager.findSystemFonts():
            if 'NimbusSans' in p.replace(' ', '') or 'nimbussans' in p.lower():
                font_manager.fontManager.addfont(p)


def use(enforce=False):
    """Apply the house style.  enforce=True also overrides fonts and sizes that legacy
    scripts set explicitly (family -> FONT, any size below MIN_PT -> MIN_PT)."""
    _ensure_font()
    matplotlib.rcParams.update(RC)
    if enforce:
        _enforce()


def _enforce():
    FP = font_manager.FontProperties
    if getattr(FP, '_house', False):
        return
    o_size, o_family = FP.set_size, FP.set_family

    def set_size(self, size):
        o_size(self, size)
        if self._size < MIN_PT:
            self._size = MIN_PT

    def set_family(self, family):
        o_family(self, ['sans-serif'])

    FP.set_size, FP.set_family, FP._house = set_size, set_family, True
    RcP = matplotlib.RcParams
    o_set = RcP.__setitem__

    def setitem(self, k, v):
        if k in ('font.family', 'font.sans-serif', 'font.serif', 'mathtext.fontset'):
            return
        if k in ('font.size', 'axes.labelsize', 'xtick.labelsize', 'ytick.labelsize',
                 'legend.fontsize', 'axes.titlesize') and isinstance(v, (int, float)):
            v = max(v, MIN_PT)
        o_set(self, k, v)

    RcP.__setitem__ = setitem


def letter(ax, l, x=-0.02, y=1.0, **kw):
    """Bold lower-case panel letter at the top left, outside the plotting area."""
    ax.text(x, y, l, transform=ax.transAxes, fontsize=LETTER_PT, fontweight='bold',
            ha='right', va='bottom', **kw)


def save(fig, stem, png=True, pdf=True):
    if pdf:
        fig.savefig(stem + '.pdf')
    if png:
        fig.savefig(stem + '.png', dpi=DPI)
    plt.close(fig)
