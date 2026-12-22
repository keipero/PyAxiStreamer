"""上段：線の向き（z）に積分した電子密度（x-y 面、断面図）。下段：x に積分（横から見た y-z 面）。"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
d, out, ks = sys.argv[1], sys.argv[2], [int(k) for k in sys.argv[3].split(",")]
W = 8
fig, axs = plt.subplots(2, len(ks), figsize=(3.3*len(ks), 7.6), gridspec_kw=dict(height_ratios=[1, .62]))
for j, k in enumerate(ks):
    z = np.load(f"{d}/ez_{k}.npz"); x = (z["arr_0"]-32e-3)*1e3; y = (z["arr_1"]-32e-3)*1e3; v = z["uniform_data"].T
    ax = axs[0, j]
    im = ax.pcolormesh(x, y, np.maximum(v, 1e12), norm=LogNorm(1e14, 1e18), cmap="viridis", shading="auto")
    ax.add_patch(plt.Circle((0, 0), 1, color="0.6"))
    rr = np.hypot(*np.meshgrid(x, y)); reach = rr[v > 1e16].max() if (v > 1e16).any() else 0
    ax.set_xlim(-W, W); ax.set_ylim(-W, W); ax.set_aspect("equal")
    ax.set_title(f"t = {float(z['time'])*1e9:.2f} ns\n最遠 {reach:.1f} mm（中心から）", fontsize=9)
    ax.set_xlabel("x [mm]"); j == 0 and ax.set_ylabel("y [mm]")
    s = np.load(f"{d}/ex_{k}.npz"); yy = (s["arr_0"]-32e-3)*1e3; zz = s["arr_1"]*1e3; w = s["uniform_data"].T
    ax = axs[1, j]
    im2 = ax.pcolormesh(yy, zz, np.maximum(w, 1e12), norm=LogNorm(1e14, 1e18), cmap="viridis", shading="auto")
    ax.axvspan(-1, 1, color="0.6"); ax.set_xlim(-W, W); ax.set_aspect("equal")
    ax.set_xlabel("y [mm]"); j == 0 and ax.set_ylabel("z（線の向き）[mm]")
fig.suptitle("3 次元・同軸（線 直径 2 mm、GND まで 30 mm）、測定電圧 51.4 kV、線の向き 8 mm の周期境界\n上：線の向きに積分した電子密度（断面）、下：x に積分（横から）", fontsize=10)
fig.colorbar(im, ax=axs.ravel().tolist(), label="積分した電子密度 [m⁻²]", shrink=.7)
fig.savefig(out, dpi=130)
