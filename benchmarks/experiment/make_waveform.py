"""オシロスコープ（LeCroy）の CSV 波形を、計算用の 2 列（時刻 ns・電圧 kV）のファイルにする。

    python benchmarks/experiment/make_waveform.py 入力.csv 出力.txt [--threshold kV]

CSV は 5 行のヘッダの後に「時刻 [s], 電圧 [V]」が続く形式。立ち上がり前の雑音を除くため、
電圧が初めて threshold（既定 0.2 kV）を超える直前の点を時刻 0・電圧 0 とし、それ以前は捨てる。
それ以降（負の反射を含む）は測定値のまま残す。計算では impulse_peak_voltage に測定のピーク
（出力ファイルの見出しに書く）を指定すると、測定と同じ振幅になる。
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--threshold", type=float, default=0.2, help="立ち上がりの判定電圧 [kV]")
    args = parser.parse_args()
    data = np.loadtxt(args.source, delimiter=",", skiprows=5)
    time, voltage = data[:, 0]*1e9, data[:, 1]*1e-3
    start = max(int(np.argmax(voltage > args.threshold)) - 1, 0)
    time, voltage = time[start:] - time[start], voltage[start:].copy()
    voltage[0] = 0.
    peak = int(np.argmax(voltage))
    rise = [float(np.interp(f*voltage[peak], voltage[:peak + 1], time[:peak + 1])) for f in (.1, .9)]
    header = (f"{Path(args.source).name}: shifted by {data[start, 0]*1e9:.3f} ns (t = 0 at the last sample before "
              f"{args.threshold} kV); peak {voltage[peak]:.3f} kV at {time[peak]:.2f} ns, "
              f"10-90% rise {rise[1] - rise[0]:.2f} ns. columns: time [ns], voltage [kV]")
    np.savetxt(args.output, np.column_stack((time, voltage)), delimiter="\t", fmt="%.6e", header=header)
    print(header)


if __name__ == "__main__":
    main()
