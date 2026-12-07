# -*- coding: utf-8 -*-
"""dev_worlds.py — tạo và lưu các 'thế giới' dùng cho vòng cải tiến (PHÁT TRIỂN) và cho kiểm tra cuối (GIỮ RIÊNG).
Hạt giống: phát triển = 3031, kiểm tra cuối = 4049. Hai bộ này KHÁC v6 (11) và v7 (2027).
Mỗi bản ghi: kịch bản, thế giới, k, X, y, chỉ số dương có nhãn."""
import os, sys, pathlib, pickle, numpy as np
from fraud_sim import World
SCEN = {'H1': (0.005, 2.0), 'H2': (0.003, 1.5)}; KS = (3, 5, 10); PI = 0.05
def build(seed_base, R):
    W = World(); out = []
    for sc, (f, dm) in SCEN.items():
        for w in range(R):
            rng = np.random.default_rng([seed_base, w]); X, y, _ = W.sample(PI, f, dm, rng)
            for k in KS:
                pos = rng.choice(np.where(y == 1)[0], k, replace=False)
                out.append(dict(sc=sc, w=w, k=k, X=X.astype(np.float32), y=y, pos=pos))
    return out
if __name__ == '__main__':
    which, R = sys.argv[1], int(sys.argv[2])            # 'dev' hoặc 'test'
    OUT = pathlib.Path(os.environ.get('PU2026_OUT', '.')); OUT.mkdir(parents=True, exist_ok=True)
    data = build(3031 if which == 'dev' else 4049, R)
    pickle.dump(data, open(OUT / f'worlds_{which}.pkl', 'wb')); print(which, len(data), 'bản ghi')
