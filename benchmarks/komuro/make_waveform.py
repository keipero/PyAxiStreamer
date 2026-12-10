"""Komuro et al. 2026 J. Phys. D の二重指数インパルス V(t) = Vmax (e^{-t/tw} - e^{-t/tr})/η を波形ファイルにする。

    python benchmarks/komuro/make_waveform.py 出力.txt [Trise_ns Twidth_ns Vmax_kV]

Trise は 10-90% 立ち上がり時間、Twidth は半値全幅。これらを満たす tr, tw を求めて、
時刻 [ns] と電圧 [kV] を書き出す。論文の時刻原点（電圧が 12 kV に達した瞬間）も表示する。
"""
import sys

import numpy as np
from scipy.optimize import brentq, fsolve

out = sys.argv[1]
rise, width, peak = (float(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (7.9, 35.0, 25.0)
t = np.arange(0., 200., 1e-3)


def shape(tr, tw):
    v = np.exp(-t/tw) - np.exp(-t/tr)
    return v/v.max()


def crossings(v, level):
    k = int(v.argmax())
    up = np.interp(level, v[:k+1], t[:k+1])
    down = np.interp(level, v[k:][::-1], t[k:][::-1])
    return up, down


def measures(tr, tw):
    v = shape(tr, tw)
    t10, _ = crossings(v, .1)
    t90, _ = crossings(v, .9)
    up, down = crossings(v, .5)
    return t90 - t10, down - up


tr, tw = fsolve(lambda p: np.subtract(measures(*np.abs(p)), (rise, width)), (rise/3, width/1.4))
tr, tw = abs(tr), abs(tw)
r, w = measures(tr, tw)
v = peak*shape(tr, tw)
t12 = crossings(v/peak, 12./peak)[0]
print(f"tr = {tr:.4f} ns, tw = {tw:.4f} ns -> Trise = {r:.3f} ns, Twidth = {w:.3f} ns, peak at {t[v.argmax()]:.2f} ns")
print(f"12 kV reached at t = {t12:.4f} ns (paper time origin)")
keep = slice(None, None, 10)  # 0.01 ns
np.savetxt(out, np.column_stack((t[keep], v[keep]))[t[keep] <= 100.], fmt="%.6e", delimiter="\t",
           header=f"Komuro 2026 double exponential: Vmax={peak} kV Trise={rise} ns Twidth={width} ns "
                  f"tr={tr:.6f} ns tw={tw:.6f} ns; 12 kV at {t12:.4f} ns. columns: time [ns], voltage [kV]")
