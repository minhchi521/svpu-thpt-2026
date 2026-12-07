# -*- coding: utf-8 -*-
import os, numpy as np, pandas as pd, pathlib, matplotlib
import matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from fraud_sim import World
import bench_fraud as B
OUT = B.OUT; FIG = pathlib.Path(os.environ.get('PU2026_FIG', '/home/claude/work/fig')); FIG.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
d = pd.read_csv(OUT / 'ket_qua_tho.csv')
order = ['IsolationForest (khong nhan)', 'Elkan-Noto', 'PU-bagging', 'uPU', 'nnPU', 'PUVR (chi phuong sai)',
         'ScalePU (bai goc, 100 epoch)', 'ScalePU + |x| (tham do)', 'ScalePU 30 epoch (tham do)']
sty = {'IsolationForest (khong nhan)': ('#888', '--'), 'Elkan-Noto': ('#1f77b4', '-'), 'PU-bagging': ('#2ca02c', '-'),
       'uPU': ('#bbb', ':'), 'nnPU': ('#d62728', '-'), 'PUVR (chi phuong sai)': ('#ff9896', '-'),
       'ScalePU (bai goc, 100 epoch)': ('#9467bd', '-'), 'ScalePU + |x| (tham do)': ('#c5b0d5', '--'), 'ScalePU 30 epoch (tham do)': ('#8c564b', '--')}
# ---- Hình 1: AUC / AP theo số nhãn
for met, lab in (('auc', 'ROC-AUC'), ('ap', 'Average Precision'), ('rec5', 'Recall @ FPR 5%')):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, sc in zip(ax, d.scenario.unique()):
        for m in order:
            g = d[(d.scenario == sc) & (d.model == m)].groupby('k')[met].agg(['mean', 'std'])
            if len(g): a.errorbar(g.index, g['mean'], yerr=g['std'], label=m, color=sty[m][0], ls=sty[m][1], marker='o', ms=3, capsize=2, lw=1.4)
        a.set_title(sc); a.set_xlabel('số ca gian lận có nhãn (k)'); a.set_xscale('log'); a.set_xticks(sorted(d.k.unique())); a.set_xticklabels(sorted(d.k.unique())); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if met == 'auc': a.axhline(0.5, color='k', lw=.6)
    ax[0].set_ylabel(lab); ax[1].legend(fontsize=7, loc='lower right'); fig.tight_layout(); fig.savefig(FIG / f'hinh1_{met}_theo_k.png', dpi=140); plt.close(fig)
# ---- Bảng
tab = d.groupby(['scenario', 'model', 'k']).auc.agg(['mean', 'std']).round(3).reset_index()
piv = tab.assign(v=lambda t: t['mean'].map('{:.3f}'.format) + ' ± ' + t['std'].map('{:.3f}'.format)).pivot_table(index=['scenario', 'model'], columns='k', values='v', aggfunc='first')
piv = piv.reindex(order, level=1); piv.to_csv(OUT / 'bang_auc.csv', encoding='utf-8-sig'); print(piv.to_string())
for met in ('ap', 'rec5'):
    t2 = d.groupby(['scenario', 'model', 'k'])[met].agg(['mean', 'std']).round(3).reset_index()
    t2.assign(v=lambda t: t['mean'].map('{:.3f}'.format) + ' ± ' + t['std'].map('{:.3f}'.format)).pivot_table(index=['scenario', 'model'], columns='k', values='v', aggfunc='first').reindex(order, level=1).to_csv(OUT / f'bang_{met}.csv', encoding='utf-8-sig')
# ---- Hình 2: bản đồ PCA bình thường vs gian lận
w = np.load(OUT / 'world_S1.npz'); X, y = w['X'], w['y']
rng = np.random.default_rng([7, 0]); W = World(); _ = W.sample(B.PI, *B.SCEN['S1_manh(f2%,D<=8.75)'], rng)
posk = {k: rng.choice(np.where(y == 1)[0], k, replace=False) for k in B.KS}
Z = PCA(2, random_state=0).fit(X[y == 0]).transform(X)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (Zp, tt) in zip(ax, ((Z, 'PCA (khớp trên dữ liệu bình thường)'), (PCA(2, random_state=0).fit_transform(X), 'PCA (trên toàn bộ)'))):
    a.scatter(*Zp[y == 0].T, s=4, c='#4c72b0', alpha=.35, label=f'bình thường (n={int((y==0).sum())})')
    a.scatter(*Zp[y == 1].T, s=9, c='#dd8452', alpha=.8, label=f'gian lận mô phỏng (n={int(y.sum())})')
    a.scatter(*Zp[posk[5]].T, s=140, marker='*', c='k', label='5 ca có nhãn'); a.set_title(tt); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / 'hinh2_pca_binhthuong_vs_gianlan.png', dpi=140); plt.close(fig)
# ---- Hình 3: phân bố điểm của hai nhóm theo từng mô hình (k=5)
pos = posk[5]; ev = np.setdiff1d(np.arange(len(y)), pos)
names = [m for m in order if (OUT / f'score_S1_k5_{m[:12].replace(" ","_")}.npy').exists()]
fig, axs = plt.subplots(3, 3, figsize=(12, 8.5)); axs = axs.ravel()
for a, m in zip(axs, names):
    s = np.load(OUT / f'score_S1_k5_{m[:12].replace(" ","_")}.npy')
    r = pd.Series(s[ev]).rank(pct=True).values; yy = y[ev]
    a.hist(r[yy == 0], bins=30, alpha=.6, color='#4c72b0', density=True, label='bình thường'); a.hist(r[yy == 1], bins=30, alpha=.7, color='#dd8452', density=True, label='gian lận')
    a.set_title(f'{m}\nAUC={roc_auc_score(yy, s[ev]):.2f}', fontsize=9); a.set_xlabel('xếp hạng điểm (0 = thấp, 1 = cao)')
axs[0].legend(fontsize=7); fig.suptitle('Phân bố xếp hạng điểm: bình thường so với gian lận (k = 5 nhãn, kịch bản mạnh)'); fig.tight_layout()
fig.savefig(FIG / 'hinh3_phan_bo_diem.png', dpi=140); plt.close(fig)
print('xong hình')
