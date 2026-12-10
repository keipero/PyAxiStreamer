"""保存済みの出力フレームから Komuro ケース（インパルス電圧）の計算を再開する。

    python benchmarks/komuro/restart.py 設定.toml 出力フォルダ 元の出力フォルダ フレーム番号 [key=value ...]

元の出力の指定フレームにある全粒子の密度を初期値にする。電圧波形はフレームの時刻だけ前にずらした
ファイルを出力フォルダに作って使うので、再開後も元の計算と同じ電圧が掛かる。
t_end は設定.toml の値を元の計算と同じ絶対時刻として読み、残りの時間だけ計算する。
出力の時刻は 0 から始まる（解析では再開時刻を足して読む。restart_offset.txt に秒で書く）。
元の出力フォルダに restart_offset.txt があれば（再開計算からの再開）、その時刻も足して絶対時刻で扱う。
key=value は設定の上書き（例: t_end=1.4e-8）で、値は Python のリテラルとして読む。
"""
import ast
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import streamer_drift_diffusion.simulation as simulation  # noqa: E402
from streamer_drift_diffusion.__main__ import load_config_file  # noqa: E402
from streamer_drift_diffusion.output import open_fields  # noqa: E402

NOT_SPECIES = {"ex", "ey", "abs_e", "gas_mask", "phi", "volume", "photoionization"}

if __name__ == "__main__":
    toml, out, source, index = sys.argv[1:5]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config_file(toml)
    overrides = {k: ast.literal_eval(v) for k, v in (a.split("=", 1) for a in sys.argv[5:])}
    config = replace(config, **overrides)
    fields = open_fields(source)
    # 元の出力自体が再開計算なら、その再開時刻を足して絶対時刻にする
    source_offset = Path(source)/"restart_offset.txt"
    offset = float(source_offset.read_text(encoding="utf-8")) if source_offset.exists() else 0.
    start = offset + float(fields.time.values[int(index)])
    frame = fields.isel(time=int(index)).load()

    # 波形（時刻 ns・電圧 kV）を start だけ前にずらす
    wave = np.loadtxt(config.voltage_waveform_file)
    shifted = wave[wave[:, 0] >= start*1e9 - 1e-9].copy()
    shifted[:, 0] -= start*1e9
    shifted[0, 0] = 0.
    shifted[0, 1] = np.interp(start*1e9, wave[:, 0], wave[:, 1])
    waveform = out/"waveform_shifted.txt"
    np.savetxt(waveform, shifted, delimiter="\t",
               header=f"{config.voltage_waveform_file} shifted by {start*1e9:.6f} ns; columns: time [ns], voltage [kV]")
    (out/"restart_offset.txt").write_text(f"{start!r}\n", encoding="utf-8")
    config = replace(config, voltage_waveform_file=str(waveform), t_end=config.t_end - start)
    print(f"restart from {source} frame {index} (t = {start*1e9:.3f} ns, V = {shifted[0, 1]:.3f} kV), "
          f"running {config.t_end*1e9:.3f} ns more", flush=True)

    base = simulation.initialize_simulation

    def from_frame(cfg):
        state = base(cfg)
        loaded = []
        for name in frame.data_vars:
            if name in NOT_SPECIES or not hasattr(state, name):
                continue
            target = getattr(state, name)
            if getattr(target, "shape", None) == frame[name].shape:
                target[:] = frame[name].values
                loaded.append(name)
        print("restored:", ", ".join(loaded), flush=True)
        return state

    simulation.initialize_simulation = from_frame
    simulation.run_simulation(config, output_dir=out)
