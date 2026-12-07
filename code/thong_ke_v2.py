# -*- coding: utf-8 -*-
"""thong_ke_v2.py — [v7] Bảng và kiểm định thống kê cho ket_qua_kho_v2.csv.

* Bảng trung bình ± độ lệch chuẩn (AUC, AP) theo kịch bản × mô hình × k.
* Kiểm định Wilcoxon theo cặp (cùng thế giới, cùng k, cùng bộ nhãn) cho các so sánh định trước:
    - mỗi mô hình PU mới (ScalePU gốc, bản cải tiến, PUICL nếu có) so với PU-bagging (mô hình kinh điển tốt nhất ở v6);
    - bản cải tiến so với ScalePU gốc.
  Gộp 3 giá trị k của mỗi kịch bản (n = số thế giới × 3 cặp). Hiệu chỉnh Holm cho toàn bộ họ so sánh.
* Kiểm định phụ, chặt hơn: gộp trung bình theo thế giới (các k trong cùng thế giới không độc lập) rồi Wilcoxon trên 12 cặp.
* Hình: AUC và AP theo k cho từng kịch bản.
"""
import os, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

OUT = pathlib.Path(os.environ.get('PU2026_OUT', '/home/claude/work/bench'))
FIG = pathlib.Path(os.environ.get('PU2026_FIG', '/home/claude/work/fig')); FIG.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(OUT / 'ket_qua_kho_v2.csv')
ORDER = ['IsolationForest (khong nhan)', 'Elkan-Noto', 'PU-bagging', 'nnPU', 'ScalePU (bai goc)',
         'ScalePU-AW+|x|+30ep (cai tien)', 'PUICL (rut gon)', 'PUICL (vua CPU)', 'PUICL (mini CPU)']
ORDER = [m for m in ORDER if m in set(d.model)]

def fmt(g): return g['mean'].map('{:.3f}'.format) + ' ± ' + g['std'].map('{:.3f}'.format)
for met in ('auc', 'ap', 'rec5'):
    t = d.groupby(['scenario', 'model', 'k'])[met].agg(['mean', 'std']).reset_index()
    t['v'] = fmt(t); p = t.pivot_table(index=['scenario', 'model'], columns='k', values='v', aggfunc='first').reindex(ORDER, level=1)
    p.to_csv(OUT / f'bang_kho_v2_{met}.csv', encoding='utf-8-sig')
    if met != 'rec5': print(f'\n== {met.upper()} ==\n', p.to_string())

pairs = [(m, 'PU-bagging') for m in ('ScalePU (bai goc)', 'ScalePU-AW+|x|+30ep (cai tien)', 'PUICL (rut gon)', 'PUICL (vua CPU)', 'PUICL (mini CPU)') if m in ORDER]
pairs.append(('ScalePU-AW+|x|+30ep (cai tien)', 'ScalePU (bai goc)'))
res = []
for sc in d.scenario.unique():
    for a, b in pairs:
        for met in ('auc', 'ap'):
            A = d[(d.scenario == sc) & (d.model == a)].set_index(['world', 'k'])[met]
            Bv = d[(d.scenario == sc) & (d.model == b)].set_index(['world', 'k'])[met]
            j = A.index.intersection(Bv.index); diff = (A[j] - Bv[j]).values
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            dw = (A[j] - Bv[j]).groupby(level='world').mean().values        # gộp theo thế giới: 12 cặp độc lập hơn
            pw = wilcoxon(dw).pvalue if np.any(dw != 0) else 1.0
            res.append(dict(scenario=sc, so_sanh=f'{a} vs {b}', chi_so=met, n_cap=len(diff), chenh_tb=diff.mean(),
                            ti_le_A_thang=(diff > 0).mean(), p=p, so_the_gioi_A_thang=int((dw > 0).sum()), n_the_gioi=len(dw), p_theo_the_gioi=pw))
r = pd.DataFrame(res).sort_values('p').reset_index(drop=True); m = len(r)
adj = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(r.p)]))   # Holm
r['p_holm'] = adj; r = r.sort_values(['scenario', 'so_sanh', 'chi_so'])
r.to_csv(OUT / 'kiem_dinh_v2.csv', index=False, encoding='utf-8-sig'); print('\n== Wilcoxon theo cặp (Holm) ==\n', r.round(4).to_string(index=False))

sty = {'IsolationForest (khong nhan)': ('#888', '--'), 'Elkan-Noto': ('#1f77b4', '-'), 'PU-bagging': ('#2ca02c', '-'),
       'nnPU': ('#d62728', '-'), 'ScalePU (bai goc)': ('#9467bd', '-'), 'ScalePU-AW+|x|+30ep (cai tien)': ('#e377c2', '-'),
       'PUICL (rut gon)': ('#ff7f0e', '-'), 'PUICL (vua CPU)': ('#ff7f0e', '-.'), 'PUICL (mini CPU)': ('#ff7f0e', '--')}
for met, lab in (('auc', 'ROC-AUC'), ('ap', 'Average Precision')):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for a, sc in zip(ax, d.scenario.unique()):
        for mname in ORDER:
            g = d[(d.scenario == sc) & (d.model == mname)].groupby('k')[met].agg(['mean', 'std'])
            a.errorbar(g.index, g['mean'], yerr=g['std'], label=mname, color=sty[mname][0], ls=sty[mname][1], marker='o', ms=3, capsize=2, lw=1.4)
        a.set_title(sc + ' — thế giới giữ riêng'); a.set_xlabel('số ca gian lận có nhãn (k)'); a.set_xticks(sorted(d.k.unique()))
        if met == 'auc': a.axhline(0.5, color='k', lw=.6)
    ax[0].set_ylabel(lab); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False); fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIG / f'hinh4_kho_v2_{met}.png', dpi=140); plt.close(fig)
print('Đã ghi bảng, kiểm định và hình vào', OUT, FIG)
