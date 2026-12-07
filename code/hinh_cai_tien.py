# -*- coding: utf-8 -*-
"""hinh_cai_tien.py — hình tiến trình các vòng cải tiến trên bộ kiểm tra cuối (diem_test.csv)."""
import os, pathlib, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); which = os.environ.get('BO', 'test')
d = pd.read_csv(OUT / f'diem_{which}.csv')
V = ['V0 ScalePU goc', 'V1 +AW+|x|+30ep', 'V2 tuyen tinh', 'V3 +phat L2 manh', 'V4 +huong nguyen mau (ban cuoi)']
lab = ['V0\nScalePU gốc', 'V1\n+AW, |x|, 30 ep', 'V2\ntuyến tính', 'V3\n+phạt L2 mạnh', 'V4\n+hướng nguyên mẫu']
REF = {'PU-bagging': ('#2ca02c', '-'), 'IsolationForest (khong nhan)': ('#666', '--'), 'Elkan-Noto': ('#1f77b4', ':'), 'nnPU': ('#d62728', '-.')}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a, met, name in zip(ax, ('auc', 'ap'), ('ROC-AUC', 'Average Precision')):
    m = [d[d.model == v][met].mean() for v in V]; s = [d[d.model == v][met].std() for v in V]
    a.errorbar(range(5), m, yerr=s, color='#e377c2', marker='o', lw=2.2, capsize=3, label='Mô hình mới qua từng vòng', zorder=5)
    for i, x in enumerate(m): a.annotate(f'{x:.2f}'.replace('.', ','), (i, x), textcoords='offset points', xytext=(8, -12), fontsize=8, color='#b0307f')
    for r, (c, ls) in REF.items():
        a.axhline(d[d.model == r][met].mean(), color=c, ls=ls, lw=1.3, label=r.replace(' (khong nhan)', ' (không nhãn)'))
    a.set_xticks(range(5)); a.set_xticklabels(lab, fontsize=8); a.set_title(name + f' — bộ kiểm tra cuối (24 thế giới)', fontsize=10); a.set_ylim(0, 1.02)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / f'hinh_cai_tien_{which}.png', dpi=150); print('ok')
