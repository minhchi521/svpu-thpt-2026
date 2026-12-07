# -*- coding: utf-8 -*-
"""tai_du_lieu_cong_khai.py — tải 3 bộ dữ liệu công khai (định dạng .npz của ADBench, Han et al., NeurIPS 2022) từ GitHub.
Dùng:  python tai_du_lieu_cong_khai.py <thư mục đích>"""
import sys, pathlib, urllib.request
URL = 'https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/{}'
D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'du_lieu_cong_khai'); D.mkdir(parents=True, exist_ok=True)
for f in ('13_fraud.npz', '2_annthyroid.npz', '6_cardio.npz'):
    if (D / f).exists(): print('đã có', f); continue
    print('tải', f, '...', flush=True); urllib.request.urlretrieve(URL.format(f), D / f)
print('Xong:', D.resolve())
