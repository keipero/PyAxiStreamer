"""5000 Td までの係数表を、同じ E/N 格子の間隔のまま上へ延ばして作り直す。

    python benchmarks/komuro/extend_table.py 元の表.json 出力.json 上限Td [--energy-max eV --energy-cells N]

元の表の E/N 点（0 Td を除く）をそのまま使い、最後の 2 点の比で上限を越えるまで点を足す。
断面積・反応機構・気体条件は元の表の metadata と同じものを使う（SHA-256 で確かめる）。
Py3BOLOS は前の E/N の EEDF から反復するので、元の点を全部たどれば 5000 Td 以下の値は元の表と一致する。
高い E/N では電子の平均エネルギーが 100〜200 eV になり、元の 900 eV のエネルギー格子では足りない
（10000 Td で移動度が約 9% ずれる）。--energy-max を上げた場合も、元の表の範囲の行は元の値に置き換え、
上に足した点だけ新しい格子の値を使う（境目の 5000 Td での差は 0.3% 以下）。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from streamer_drift_diffusion.plasma_chemistry import generate_reaction_table  # noqa: E402

CROSS_SECTIONS = root.parents[1]/"1Dstreamer/streamer_1d/Bolsig/Biagi_N2_O2_1026.txt"
MECHANISMS = root/"streamer_drift_diffusion/data"

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("max_td", type=float)
parser.add_argument("--energy-max", type=float)
parser.add_argument("--energy-cells", type=int)
args = parser.parse_args()
old = json.loads(args.source.read_text(encoding="utf-8"))
meta = old["metadata"]
mechanism = MECHANISMS/meta["mechanism_file"]
for path, key in ((CROSS_SECTIONS, "source_sha256"), (mechanism, "mechanism_sha256")):
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta[key]:
        raise SystemExit(f"{path} differs from the file used for {args.source}")
fields = list(old["field_td"][1:])
ratio = fields[-1]/fields[-2]
while fields[-1] < args.max_td:
    fields.append(fields[-1]*ratio)
start = time.time()
data = generate_reaction_table(
    CROSS_SECTIONS, np.array(fields), temperature=meta["temperature"],
    nitrogen_fraction=meta["nitrogen_fraction"],
    energy_max=args.energy_max or meta["energy_max_ev"],
    energy_cells=args.energy_cells or meta["energy_cells"], mechanism_path=mechanism)
n = len(old["field_td"])
assert np.allclose(data["field_td"][:n], old["field_td"], rtol=1e-12)
for key in ("rates_si", "mobility_n_per_m_v_s", "diffusion_n_per_m_s", "mean_energy_ev"):
    data[key][:n] = old[key]
data["metadata"]["rows_from_source"] = {"file": args.source.name, "rows": n,
                                        "max_td": old["field_td"][-1],
                                        "energy_max_ev": meta["energy_max_ev"],
                                        "energy_cells": meta["energy_cells"]}
args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
print(f"{len(fields)} points up to {fields[-1]:.1f} Td in {time.time() - start:.0f} s -> {args.output}")
