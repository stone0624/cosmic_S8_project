"""從一組 cobaya MCMC 鏈算出參數的協方差矩陣，存成 cobaya 可讀的 .covmat (當 MCMC 的提議分布用)

用法：
  例（作者 Zenodo 上的 ΛCDM、方法 C 的鏈）：
  python make_covmat_from_chain.py \
      combine_dr21/fits/cobaya_fixinput_noemu/lcdm/offdiag_mock/desi_all_schoneberg_ns10 \
      desi15_lcdm_proposal.covmat

計算步驟：
  1. 讀資料夾裡所有 chain.N.txt 第一行是欄位名稱
  2. 每條鏈丟掉前 burn-in 比例的樣本（還沒收斂的部分），再把各鏈接起來
  3. 取出要的參數欄[PARAMS], 用 weight 欄當權重算加權平均與加權協方差：
        C_ij = Σ w (x_i - x̄_i)(x_j - x̄_j) / Σ w
  4. 寫成 cobaya 的 covmat 格式：第一行 "# 參數名…"，接著是矩陣
"""
import sys
import glob
import numpy as np

PARAMS = ["logA", "ns", "H0", "ombh2", "omch2"]


def main():
    folder, out = sys.argv[1], sys.argv[2]
    burn = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3

    files = sorted(glob.glob(folder.rstrip("/") + "/chain.[0-9]*.txt"))
    if not files:
        raise SystemExit(f"{folder} find no chain.N.txt")
    header = open(files[0]).readline().lstrip("#").split()
    missing = [p for p in PARAMS + ["weight"] if p not in header]
    if missing:
        raise SystemExit(f"in chains, no:{missing}")

    pieces = []
    for f in files:
        a = np.loadtxt(f, ndmin=2)
        pieces.append(a[int(burn * len(a)):])
        print(f"{f}：{len(a)} row, throw {int(burn * len(a))} rows burn-in, remain {len(pieces[-1])} rows")
    a = np.vstack(pieces)

    w = a[:, header.index("weight")]
    x = np.column_stack([a[:, header.index(p)] for p in PARAMS])
    mean = np.average(x, axis=0, weights=w)
    d = x - mean
    cov = (d * w[:, None]).T @ d / w.sum()

    print(f"\ntotal {len(a)} row sample, total weight {w.sum():.0f}")
    for p, m, s in zip(PARAMS, mean, np.sqrt(np.diag(cov))):
        print(f"  {p:6s} {m:.5f} ± {s:.5f}")
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise SystemExit("covariance matrix is not positive definite, cannot be used as covmat")

    with open(out, "w") as f:
        f.write("# " + " ".join(PARAMS) + "\n")
        for row in cov:
            f.write(" ".join(f"{v: .8e}" for v in row) + "\n")
    print(f"\nalready written to {out}")


if __name__ == "__main__":
    main()