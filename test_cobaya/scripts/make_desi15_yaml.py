"""用 DESI1.5 的 C 類協方差檔（mocks_w_chain_blockdiag）產生 desi_shapefit 的資料 yaml。

用法：
  python make_desi15_yaml.py <DESI1.5 資料夾> [輸出檔名，預設 desi15_shapefit_data.yaml]

會自動填好：params_order、fiducial、每個 tracer 的 z_eff（論文表 1）、cov（從 .npy 讀，取 (C+Cᵀ)/2）
留空（null）：mean —— 等作者給 MAP 資料向量後手動填，每個 tracer 6 個數
"""
import os
import sys
import glob
import numpy as np

# 參數順序：依論文正文 §3.2 式 (3.7) 與 §3.4（dm 在 df 前面）
ORDER = ["qiso_sf", "qap_sf", "dm", "df", "qiso_bao", "qap_bao"]

# (名稱, 檔名中 ShapeFit 的 tracer, 檔名中 BAO 的 tracer, z 範圍, z_eff)；z_eff 取自論文表 1
TRACERS = [
    ("LRG1", "LRG",     "LRG",               "0.4-0.6", 0.510),
    ("LRG2", "LRG",     "LRG",               "0.6-0.8", 0.706),
    ("LRG3", "LRG",     "LRG+ELG_LOPnotqso", "0.8-1.1", 0.920),   # SF: LRG3 (0.920)；BAO: LRG3+ELG1 (0.930)
    ("ELG2", "ELG_LOP", "ELG_LOP",           "1.1-1.6", 1.317),
    ("QSO",  "QSO",     "QSO",               "0.8-2.1", 1.491),
]

HEADER = """\
# DESI1.5（Forero-Sánchez+26, arXiv:2602.18761）：DR1 ShapeFit + DR2 BAO 聯合協方差（方法 C）
# 由 make_desi15_yaml.py 自動產生。cov 來自 covariance_mocks_w_chain_blockdiag_*.npy
#
# 待填：mean（每個 tracer 6 個 MAP 值，順序依 params_order）—— 需要向作者索取
# 假設（待作者確認）：
#   - params_order 依論文正文 (dm 在 df 前)
#   - fiducial = AbacusSummit c000（= Planck 2018 ΛCDM），DESI DR1/DR2 的標準 fiducial
#   - LRG3 的 z_eff 用 ShapeFit 的 0.920；BAO 部分 (LRG3+ELG1) 是 0.930，差 0.01 對比值 q 的影響遠小於誤差
# BGS、Lyα 不在這裡：另外用 cobaya 的 bao.desi_dr2.desi_bao_bgs / desi_bao_lya
"""

FIDUCIAL = """\
fiducial:   # AbacusSummit c000
  H0: 67.36
  ombh2: 0.02237
  omch2: 0.1200
  As: 2.0830e-9
  ns: 0.9649
  mnu: 0.06
  nnu: 3.044
  num_massive_neutrinos: 1
"""


def find_file(folder, sf, bao, z):
    pat = f"covariance_mocks_w_chain_blockdiag*_bao_dr2_{bao}_w_rotated_shapefit_dr1_{sf}_GCcomb_z{z}.npy"
    hits = glob.glob(os.path.join(folder, pat))
    if len(hits) != 1:
        raise SystemExit(f"找不到唯一的檔案（找到 {len(hits)} 個）：{pat}")
    return hits[0]


def fmt_row(v):
    return "[" + ", ".join(f"{x: .6e}" for x in v) + "]"


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    folder = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "desi15_shapefit_data.yaml"

    lines = [HEADER, f"params_order: [{', '.join(ORDER)}]\n", FIDUCIAL, "tracers:"]
    for name, sf, bao, z, zeff in TRACERS:
        fn = find_file(folder, sf, bao, z)
        c = np.load(fn, allow_pickle=False)
        if c.shape != (6, 6):
            raise SystemExit(f"{fn} 的形狀是 {c.shape}，不是 6×6")
        c = (c + c.T) / 2
        emin = np.linalg.eigvalsh(c).min()
        if emin <= 0:
            raise SystemExit(f"{fn} 不是正定（最小特徵值 {emin:.2e}）")
        sig = np.sqrt(np.diag(c))
        lines += [f"  - name: {name}",
                  f"    file: {os.path.basename(fn)}",
                  f"    z_eff: {zeff}",
                  f"    # sigma: {', '.join(f'{n}={s:.4f}' for n, s in zip(ORDER, sig))}",
                  f"    mean: [null, null, null, null, null, null]   # 待填：{', '.join(ORDER)}",
                  "    cov:"]
        lines += [f"      - {fmt_row(r)}" for r in c]
        print(f"{name:5s} z_eff={zeff:.3f}  ← {os.path.basename(fn)}")

    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已寫入 {out}；mean 還是 null，填好之前 likelihood 會報錯（這是預期的）")


if __name__ == "__main__":
    main()