"""保存済みの出力フレームから Bagheri ケース1の計算を再開する。

    python benchmarks/bagheri2018/restart.py 設定.toml 出力フォルダ 元の出力フォルダ フレーム番号 [key=value ...]

元の出力の指定フレーム（電子・イオン・中性粒子の密度）を初期値にし、run.py と同じ差し替え
（平行平板の解析Laplace電場、光電離なし）で計算する。続きの時刻はフレームの時刻から数え、
t_end と output_interval は設定.toml の値（元の計算と同じ絶対時刻）をそのまま使う。
出力の時刻は 0 から始まるので、analyze.py の t には再開時刻を足して読む。
key=value は設定の上書き（例: t_end=1e-8）で、値は Python のリテラルとして読む。
"""
import ast
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import run as bench  # noqa: E402  (電場・光電離・初期条件の差し替えを適用する)
import streamer_drift_diffusion.simulation as simulation  # noqa: E402
from streamer_drift_diffusion.output import open_fields  # noqa: E402

SPECIES = ("ne", "n2p", "o2p", "om", "o2m", "n2", "o2", "n2o", "o")

if __name__ == "__main__":
    toml, out, source, index = sys.argv[1:5]
    config = bench.load_config(toml)
    overrides = {k: ast.literal_eval(v) for k, v in (a.split("=", 1) for a in sys.argv[5:])}
    fields = open_fields(source)
    start = float(fields.time.values[int(index)])
    frame = fields.isel(time=int(index)).load()
    config = replace(config, **overrides)
    config = replace(config, t_end=config.t_end - start)
    print(f"restart from {source} frame {index} (t = {start*1e9:.3f} ns), "
          f"running {config.t_end*1e9:.3f} ns more", flush=True)
    base = simulation.initialize_simulation

    def from_frame(cfg):
        state = base(cfg)
        for name in SPECIES:
            if hasattr(state, name) and name in frame:
                getattr(state, name)[:] = frame[name].values
        return state

    simulation.initialize_simulation = from_frame
    simulation.run_simulation(config, output_dir=out)
