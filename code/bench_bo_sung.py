# -*- coding: utf-8 -*-
"""bench_bo_sung.py — Các thí nghiệm bổ sung xử lý hạn chế (chạy theo MODE, có thể tiếp tục khi bị ngắt).

MODE=tune      : tinh chỉnh nnPU/ScalePU (lr × weight decay) trên THẾ GIỚI PHÁT TRIỂN THPT (hạt giống 1212), chọn theo AP.
MODE=baseline  : trên đúng 72 thế giới kiểm tra của SV-PU (THPT 2121, công khai 3232): thêm Rocchio không trọng số, LOF,
                 ECOD, PU-bagging dùng SVM, nnPU/ScalePU đã tinh chỉnh.
MODE=bo_moi    : 4 bộ ADBench mới (mammography, pendigits, satellite, shuttle), hạt giống 3232, đủ mọi mô hình.
MODE=sar       : chọn nhãn LỆCH về ca dễ thấy (SAR) so với ngẫu nhiên (SCAR), và tỷ lệ gian lận thật π = 1%, 10%. Hạt giống 4141.
MODE=nam       : chỉ dùng đơn vị của nhóm năm đầu (2018–2020) hoặc nhóm năm sau (2022–2024). Hạt giống 5151.
MODE=thamchieu : cùng thế giới, so giao thức «tham chiếu sạch» (phổ quốc gia, thống kê tương đối, chuẩn hoá từ dữ liệu gốc)
                 với giao thức «quan sát được» (tính lại toàn bộ từ dữ liệu ĐÃ bị cài gian lận). Hạt giống 6161.
"""
import os, sys, time, json, pathlib, importlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import SVC
MODE = os.environ.get('MODE', 'baseline')
OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True); FO = OUT / f'diem_{MODE}.csv'
PUB = pathlib.Path(os.environ.get('PUB_DATA', '.')); PI = 0.05; NMAX = 4000; KS = (3, 5, 10)
R = int(os.environ.get('BS_WORLDS', '12'))
import pu_models2026 as M, scalepu_plus as S, sv_pu as SV
BE = list(SV.CHUYEN_GIA)
# ---------- mô hình bổ sung
def rocchio_w1(X, p, w): U = np.setdiff1d(np.arange(len(X)), p); return X @ S.proto_dir(X, p, U, None)
def lof(X, p, w): return -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_
def ecod(X, p, w):
    n = len(X); r = np.argsort(np.argsort(X, 0), 0) + 1.0
    pl = r / n; pr = (n - r + 1) / n; sk = ((X - X.mean(0)) ** 3).mean(0)
    pa = np.where(sk < 0, pl, pr)
    return np.maximum.reduce([-np.log(pl).sum(1), -np.log(pr).sum(1), -np.log(pa).sum(1)])
def pu_bag_svm(X, p, w, T=50, k_min=10):
    rng = np.random.default_rng(w); n = len(X); u = np.setdiff1d(np.arange(n), p); K = min(max(len(p), k_min), len(u) // 2)
    acc = np.zeros(n); cnt = np.zeros(n)
    for t in range(T):
        sub = rng.choice(u, K, replace=False); y = np.r_[np.ones(len(p)), np.zeros(K)]
        clf = SVC(kernel='rbf', gamma='scale', class_weight='balanced').fit(np.vstack([X[p], X[sub]]), y)
        oob = np.setdiff1d(u, sub); acc[oob] += clf.decision_function(X[oob]); cnt[oob] += 1
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0); out[p] = out[u].max(); return out
BASE_MOI = {'Rocchio (khong trong so)': rocchio_w1, 'LOF': lof, 'ECOD': ecod, 'PU-bagging (SVM)': pu_bag_svm}
TUNE_F = OUT / 'tinh_chinh_nnpu_scalepu.json'
def tuned():
    if not TUNE_F.exists(): return {}
    best = json.load(open(TUNE_F))
    return {'nnPU (tinh chinh)': lambda X, p, w: M.nnpu(X, p, PI, w, **best['nnPU']),
            'ScalePU (tinh chinh)': lambda X, p, w: M.scalepu(X, p, PI, w, **best['ScalePU'])}
# ---------- thế giới
def thpt_worlds(seed, scen, R, pi=PI, idx_filter=None):
    from fraud_sim_b import WorldB
    W = WorldB()
    for sc, kinds in scen.items():
        for w in range(R):
            rng = np.random.default_rng([seed, w]); X, y, lab = W.sample_kind(pi, kinds, rng); yield sc, w, X, y, rng
SCEN = {'A_nang_diem': [('A', 0.005, 2.0)], 'B_don_nguong': [('B', 0.10, 2.0)], 'C_hon_hop': [('A', 0.005, 2.0), ('B', 0.10, 2.0)]}
def pub_worlds(names, seed, R):
    files = {'fraud': '13_fraud.npz', 'annthyroid': '2_annthyroid.npz', 'cardio': '6_cardio.npz', 'mammography': '23_mammography.npz',
             'pendigits': '28_pendigits.npz', 'satellite': '30_satellite.npz', 'shuttle': '32_shuttle.npz'}
    for bo in names:
        d = np.load(PUB / files[bo]); X0 = d['X'].astype(np.float64); y0 = d['y'].astype(int); X0 = ((X0 - X0.mean(0)) / (X0.std(0) + 1e-9)).astype(np.float32)
        P = np.where(y0 == 1)[0]; N = np.where(y0 == 0)[0]
        for w in range(R):
            r = np.random.default_rng([seed, w]); n = int(min(NMAX, len(N) / (1 - PI), 0.8 * len(P) / PI)); npos = int(round(PI * n))
            idx = np.r_[r.choice(P, npos, replace=False), r.choice(N, n - npos, replace=False)]; r.shuffle(idx); yield bo, w, X0[idx], y0[idx], r
def danh_gia(rows, bo, w, k, y, ev, sc, extra=None):
    for m, s in sc.items():
        rows.append(dict(bo=bo, w=w, k=k, model=m, auc=roc_auc_score(y[ev], s[ev]), ap=average_precision_score(y[ev], s[ev]),
                         p20=float(y[ev][np.argsort(-s[ev])[:20]].mean()), **(extra or {})))
def svpu_all(X, pos, w):
    diem = {m: SV.CHUYEN_GIA[m](X, pos, w) for m in BE}; Rk = {m: SV.hang_giau(X, pos, w, m) for m in BE}
    sc = dict(diem); sc['SV-PU'] = SV.ghep(diem, Rk, BE)[0]; return sc
def save(rows): pd.DataFrame(rows).to_csv(FO, index=False)
# ---------- chạy
if __name__ == '__main__':
    B = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    rows = pd.read_csv(FO).to_dict('records') if FO.exists() else []
    done = {(r['bo'], r['w']) for r in rows} | {(r['bo'], r['w'], r.get('cfg', '')) for r in rows}
    def het(): return time.time() - t0 > B
    if MODE == 'tune':
        GRID = [dict(lr=lr, wd=wd) for lr in (1e-3, 3e-4) for wd in (1e-4, 1e-3, 1e-2)]
        for sc, w, X, y, rng in thpt_worlds(1212, SCEN, 2):
            if (sc, w) in done: continue
            if het(): print('HET NGAN SACH', flush=True); sys.exit(0)
            for k in KS:
                pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                for g in GRID:
                    for mn, f in (('nnPU', M.nnpu), ('ScalePU', M.scalepu)):
                        s = f(X, pos, PI, w, **g); rows.append(dict(bo=sc, w=w, k=k, model=mn, cfg=json.dumps(g), ap=average_precision_score(y[ev], s[ev]), auc=roc_auc_score(y[ev], s[ev])))
            save(rows); print(sc, w, f'{time.time()-t0:.0f}s', flush=True)
        d = pd.DataFrame(rows); best = {}
        for mn in ('nnPU', 'ScalePU'):
            t = d[d.model == mn].groupby('cfg').ap.mean().sort_values(); best[mn] = json.loads(t.index[-1]); print(mn, t.round(3).to_dict())
        json.dump(best, open(TUNE_F, 'w')); print('CHON', best)
    elif MODE in ('baseline', 'bo_moi'):
        TU = tuned()
        if MODE == 'baseline':
            gen = list(thpt_worlds(2121, SCEN, R)) if os.environ.get('BS_PHAN', 'ca') in ('ca', 'thpt') else []
            gen = (x for x in gen + (list(pub_worlds(['annthyroid', 'cardio', 'fraud'], 3232, R)) if os.environ.get('BS_PHAN', 'ca') in ('ca', 'ck') else []))
        else:
            sys.path.insert(0, str(pathlib.Path(os.environ.get('PUICL_OFF', pathlib.Path(__file__).resolve().parent.parent / 'ben_ngoai'))))
            import bench_svpu as BS
            gen = pub_worlds(os.environ.get('BS_BO', 'mammography,pendigits,satellite,shuttle').split(','), 3232, R)
        for bo, w, X, y, rng in gen:
            if (bo, w) in done: continue
            if het(): print('HET NGAN SACH', flush=True); sys.exit(0)
            for k in KS:
                pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                sc = {m: f(X, pos, w) for m, f in BASE_MOI.items()}; sc.update({m: f(X, pos, w) for m, f in TU.items()})
                if MODE == 'bo_moi':
                    diem = {m: SV.CHUYEN_GIA[m](X, pos, w) for m in BE}; Rk = {m: SV.hang_giau(X, pos, w, m) for m in BE}
                    sc.update(diem); sc.update({m: f(X, pos, w) for m, f in BS.KHAC.items()}); sc.update(BS.bien_the(diem, Rk))
                danh_gia(rows, bo, w, k, y, ev, sc)
            save(rows); print(bo, w, f'{time.time()-t0:.0f}s', flush=True)
    elif MODE == 'sar':
        from fraud_sim_b import WorldB
        W = WorldB(); CF = [('SCAR', 0.05), ('SAR', 0.05), ('SCAR', 0.01), ('SCAR', 0.10)]
        for sc, kinds in SCEN.items():
            for mech, pi in CF:
                bo = f'{sc}|{mech}|pi={pi}'
                for w in range(8):
                    if (bo, w) in done: continue
                    if het(): print('HET NGAN SACH', flush=True); sys.exit(0)
                    rng = np.random.default_rng([4141, w]); X, y, lab = W.sample_kind(pi, kinds, rng)
                    ok = ~W.meta.thieu_du_lieu.values; Xc = W.X_clean[ok]
                    inten = np.linalg.norm(X - Xc, axis=1)              # độ «dễ thấy»: mức đặc trưng bị dịch khỏi bản gốc
                    P = np.where(y == 1)[0]; rk = np.argsort(np.argsort(inten[P])) + 1.0
                    for k in KS:
                        if mech == 'SCAR': pos = rng.choice(P, k, replace=False)
                        else: pr = rk ** 3; pos = rng.choice(P, k, replace=False, p=pr / pr.sum())
                        ev = np.setdiff1d(np.arange(len(y)), pos)
                        danh_gia(rows, bo, w, k, y, ev, svpu_all(X, pos, w), dict(kich_ban=sc, co_che=mech, pi=pi))
                    save(rows); print(bo, w, f'{time.time()-t0:.0f}s', flush=True)
    elif MODE == 'nam':
        from fraud_sim_b import WorldB
        W = WorldB(); nam = W.meta.nam.values; ok = ~W.meta.thieu_du_lieu.values
        NHOM = {'2018-2020': (2018, 2020), '2022-2024': (2022, 2024)}
        for sc, kinds in SCEN.items():
            for g, (a0, a1) in NHOM.items():
                bo = f'{sc}|{g}'
                for w in range(8):
                    if (bo, w) in done: continue
                    if het(): print('HET NGAN SACH', flush=True); sys.exit(0)
                    rng = np.random.default_rng([5151, w]); sel = np.where(ok & (nam >= a0) & (nam <= a1))[0]
                    nf = max(2, int(round(PI * len(sel)))); fr = rng.choice(sel, nf, replace=False); grp = np.array_split(rng.permutation(fr), len(kinds))
                    X = W.X_clean.copy(); y = np.zeros(len(X), int)
                    for gg, (kind, f, prm) in zip(grp, kinds): X[gg] = W.tampered_kind(kind, f, prm)[gg]; y[gg] = 1
                    X, y = X[sel], y[sel]
                    for k in KS:
                        pos = rng.choice(np.where(y == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(y)), pos)
                        danh_gia(rows, bo, w, k, y, ev, svpu_all(X, pos, w), dict(kich_ban=sc, nhom_nam=g))
                    save(rows); print(bo, w, f'{time.time()-t0:.0f}s', flush=True)
    elif MODE == 'thamchieu':
        from fraud_sim_b import WorldB, bunch_hist
        from fraud_sim import tamper_hist, YEARS_MAIN, F
        W = WorldB(); df = W.df_all; bins = W.bins; main_pos = np.where(df.nam.isin(YEARS_MAIN).values)[0]
        ok = ~W.meta.thieu_du_lieu.values; idx = np.where(ok)[0]
        raw = df[bins].values.astype(float); n_thi = df['n_thi'].values
        D = raw / np.where(raw.sum(1, keepdims=True) > 0, raw.sum(1, keepdims=True), 1)
        def feats(dfm, sach):
            if sach:
                fm, _ = F.finalize_relative(F.compute_all_features(dfm, ref_override=W.ref), W.mats['rel_stats'])
                fm = fm[fm.nam.isin(YEARS_MAIN)].reset_index(drop=True)
                X = np.nan_to_num(W.mats['scaler'].transform(fm[F.ALL_FEATURE_COLS]), nan=0.0)
                return pd.DataFrame(X, columns=F.ALL_FEATURE_COLS)[W.cols].values.astype(np.float32)
            raw_abs = F.compute_all_features(dfm); fm, _ = F.finalize_relative(raw_abs, F.fit_relative_stats(raw_abs))
            fm = fm[fm.nam.isin(YEARS_MAIN)].reset_index(drop=True); sc_f, _, _ = F.normalize_features(fm)
            return sc_f[W.cols].fillna(0).values.astype(np.float32)
        for sc, kinds in SCEN.items():
            for w in range(8):
                if (sc, w) in done: continue
                if het(): print('HET NGAN SACH', flush=True); sys.exit(0)
                rng = np.random.default_rng([6161, w]); nf = max(2, int(round(PI * len(idx)))); fr = rng.choice(idx, nf, replace=False)
                grp = np.array_split(rng.permutation(fr), len(kinds)); newc = raw.copy(); y = np.zeros(len(W.X_clean), int)
                for gg, (kind, f, prm) in zip(grp, kinds):
                    y[gg] = 1
                    for j in gg:
                        i = main_pos[j]; cnt = D[i] * n_thi[i]
                        newc[i] = tamper_hist(cnt, rng, f, prm) if kind == 'A' else bunch_hist(cnt, rng, f, rong=prm)
                dfm = df.copy(); dfm[bins] = newc
                Xs = feats(dfm, True)[idx]; Xo = feats(dfm, False)[idx]; yy = y[idx]
                for k in KS:
                    pos = rng.choice(np.where(yy == 1)[0], k, replace=False); ev = np.setdiff1d(np.arange(len(yy)), pos)
                    for proto, X in (('sach', Xs), ('quan_sat', Xo)):
                        danh_gia(rows, sc, w, k, yy, ev, svpu_all(X, pos, w), dict(giao_thuc=proto))
                save(rows); print(sc, w, f'{time.time()-t0:.0f}s', flush=True)
    print('XONG', flush=True)
