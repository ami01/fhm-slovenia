#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10ze -- Earth Systems and Environment versions of four Online Resource figures (2026-12-23).

Reuses the builders of 10h_nh_house_figures.py (data and drawing unchanged) and moves the
labels that lay over data or axis ticks:
  FigS02_transferability          regime names beside their points, not on the axis
  FigS_catchment_verification     Spearman's rho above each panel
  Fig06_spatial_skill_and_cn      Spearman's rho above panels c and d
  Fig04_validation_design_roc     panel letters b and c clear of the tick labels

    conda run -n rapids_env python3 00_Scripts/10ze_ese_figures.py
Outputs: Manuscript/ESE/figures/supplementary/<name>.{pdf,png}
"""
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('f10h', os.path.join(HERE, '10h_nh_house_figures.py'))
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
OUT = os.path.join(h.ROOT, 'Manuscript', 'ESE', 'figures', 'supplementary')


def save(fig, name, supp=False):
    for ax in fig.axes:
        xl = ax.get_xlabel()
        for t in ax.texts:
            s = t.get_text()
            if s.startswith('ρ') and xl.startswith('Flood share'):
                t.set_transform(ax.transAxes); t.set_position((1.0, 1.03)); t.set_ha('right'); t.set_va('bottom')
            elif s in ('sub-Pannonian', 'Dinaric karst'):
                right = s == 'sub-Pannonian'
                t.set_position((6 if right else -6, 0)); t.set_ha('left' if right else 'right'); t.set_va('center')
                ax.set_ylim(-0.55, 2.45)
            elif s in ('b', 'c') and xl == 'False positive rate':
                t.set_position((-0.02, 1.05))
    h.P.save(fig, os.path.join(OUT, name)); print('wrote', name)


h.save = save
if __name__ == '__main__':
    h.s_transfer(); h.s_catchments(); h.fig06(); h.fig04()
