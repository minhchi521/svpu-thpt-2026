# Mốc so sánh trên bộ phát triển (chạy đầu tiên). Các tệp screen*.py dùng tên mô hình ở đây.
import sys; sys.path.insert(0, '..')
import pu_models2026 as M
from danh_gia_vong import run, compare
B = {'IsolationForest': lambda X,p,w: M.isolation_forest(X,w), 'Elkan-Noto': lambda X,p,w: M.elkan_noto(X,p,w),
     'PU-bagging': lambda X,p,w: M.pu_bagging(X,p,seed=w), 'nnPU': lambda X,p,w: M.nnpu(X,p,.05,w),
     'ScalePU goc': lambda X,p,w: M.scalepu(X,p,.05,w), 'V1 ScalePU-AW': lambda X,p,w: M.scalepu_aw(X,p,.05,w,absx=True,epochs=30)}
for n, f in B.items(): run(n, f)
compare('V1 ScalePU-AW', ['IsolationForest', 'Elkan-Noto', 'PU-bagging', 'nnPU', 'ScalePU goc'])
