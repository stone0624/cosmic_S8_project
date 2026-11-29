"""快速檢查一條 DETG chain：關鍵參數、A_L、各 chain 長度與收斂。
"""

import sys
from detg_common import (load, stat, corr, has, describe, convergence, cli_spec,
                         _chain_files, _nrows, BURN)

s, meta = load(cli_spec(sys.argv[1:], "camb_detg_p1/run"))
print(describe(meta))
print(f"growth 設定（各 likelihood）：{meta['growth_opts']}\n")

for n in ["beta_detg", "Alens", "sigma8", "sigma8_lcdm", "S8", "S8_lcdm", "om_m", "H0", "logA", "tau", "A_planck"]:
    st = stat(s, n)
    if st:
        print(f"{n:14s} = {st[0]:.4f} +- {st[1]:.4f}")

if has(s, "Alens"):
    m, sd = stat(s, "Alens")
    print(f"\nA_L - 1 = {(m - 1) / sd:+.2f} sigma；r(beta, A_L) = {corr(s, 'beta_detg', 'Alens'):+.3f}")
    print("  |r| > 0.5：beta 與 A_L 在競爭同一個特徵（Planck lensed Cl 的平滑效應），需與 A_L=1 的 chain 對照")

print("\n各 chain 檔（burn-in 前的列數）：")
for r in meta["roots"]:
    for f in _chain_files(r):
        n = _nrows([f])
        print(f"  {r.split('/')[-1]}: {f.split('/')[-1]:24s} n = {n}  (去掉前 {BURN:.0%} 後 {int(n * (1 - BURN))})")

cv = convergence(meta["roots"])
for k, v in cv.items():
    if k.startswith("progress"):
        print(f"\ncobaya {k} 最後一列：{v}   （Rminus1 < 0.02 為收斂）")
for k, v in cv.items():
    if not k.startswith("progress"):
        print(f"單變數 R-1 [{k}] = {v:.4f}   （所有 root 的所有 chain 檔一起算）")
if not cv:
    print("\n(無法計算 R-1：需要 >= 2 條 chain 檔或 .progress)")