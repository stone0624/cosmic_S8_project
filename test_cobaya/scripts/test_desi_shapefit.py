"""desi_shapefit.py 的自我檢查（不需要真的 DESI 資料；用一份假資料檔）。

python test_desi_shapefit.py

[1] 在 DESI fiducial 宇宙學、beta=0：q_iso = q_ap = df = 1（誤差 < 1e-3）
[2] beta != 0：df 的變化 = sqrt(alpha) f_DETG / f_LCDM（解析式），q 不變
[3] 改 H0：q 與 df 都跟著變（確認背景與振幅確實有接上）
[4] DESI1.5 的 6 參數格式（_sf / _bao 後綴）：
    - use 包含 df：beta=0 時 logL=0，beta!=0 時 logL<0
    - use 不包含 df：beta=0 時 logL=0，beta!=0 時 logL=0（因為沒有 df 來約束 beta
"""
import os
import sys
import tempfile
import numpy as np
import yaml
from cobaya.model import get_model

FILE = os.path.dirname("/home/andromeda/cosmo_practice/test_cobaya/scripts")
sys.path.insert(0, FILE)

FID = dict(H0=67.36, ombh2=0.02237, omch2=0.1200, As=2.0830e-9, ns=0.9649, mnu=0.06, nnu=3.044)
ZS = [0.295, 0.510, 0.706, 1.491]

mock = {"params_order": ["qiso", "qap", "df", "dm"], "fiducial": FID,
        "tracers": [{"name": f"T{i}", "z_eff": z, "mean": [1, 1, 1, 0],
                     "cov": (np.diag([4e-4, 4e-4, 1e-2, 4e-3])).tolist()} for i, z in enumerate(ZS)]}
fn = os.path.join(tempfile.mkdtemp(), "mock.yaml")
with open(fn, "w") as f:
    yaml.safe_dump(mock, f)

FIT = "desi_shapefit.DESIShapeFit"


def model(growth, p=1.0, free="beta_detg"):
    params = dict(FID, tau=0.0544)
    if free == "beta_detg":
        params["beta_detg"] = {"prior": {"min": -1, "max": 0.99}}
    else:                                   # free == "H0"
        params["H0"] = {"prior": {"min": 60, "max": 75}}
    info = {"theory": {"camb": {"extra_args": {"num_massive_neutrinos": 1}}},
            "likelihood": {FIT: {"python_path": FILE, "data_file": fn, "growth_model": growth, "p_detg": p}},
            "params": params}
    return get_model(info)


ok = True
for p in (1.0, 3.0):
    m = model("detg", p)
    L = m.likelihood[FIT]
    m.loglikes({"beta_detg": 0.0})
    pr = L.predictions()
    dev = max(np.max(np.abs(pr[k] - 1)) for k in ("qiso", "qap", "df"))
    print(f"[1] p={p:g} beta=0：max|q-1|, |df-1| = {dev:.1e}   (should < 1e-3)")
    ok &= dev < 1e-3
    for beta in (0.3, -0.2):
        m.loglikes({"beta_detg": beta})
        pr = L.predictions()
        P, z = m.provider, L.zs
        om = P.get_param("omegam")
        x = 1 / (om * (1 + z) ** 3 + 1 - om)
        a = 1 - beta * x ** p
        fl = P.get_fsigma8(z) / P.get_sigma8_z(z)
        expect = np.sqrt(a) * (fl - 1.5 * beta * p * om * (1 + z) ** 3 * x * x ** p / a) / fl
        rel = np.max(np.abs(pr["df"] / expect - 1))
        qdev = max(np.max(np.abs(pr[k] - 1)) for k in ("qiso", "qap"))
        print(f"[2] p={p:g} beta={beta:+.1f}：df = {np.round(pr['df'], 4)}，與解析式相對差 {rel:.1e}，"
              f"q  {qdev:.1e}   (should < 1e-3)")
        ok &= rel < 1e-3 and qdev < 1e-3

m = model("none", free="H0")
L = m.likelihood[FIT]
for H0 in (67.36, 70.0):
    m.loglikes({"H0": H0})
    pr = L.predictions()
    print(f"[3] LCDM H0={H0}: q_iso={np.round(pr['qiso'], 4)} df={np.round(pr['df'], 4)}")

# [4] DESI1.5 的 6 參數格式（_sf / _bao 後綴）
mock6 = {"params_order": ["qiso_sf", "qap_sf", "dm", "df", "qiso_bao", "qap_bao"], "fiducial": FID,
         "tracers": [{"name": "LRG1", "z_eff": 0.510, "mean": [1, 1, 0, 1, 1, 1],
                      "cov": np.diag([4e-4, 9e-4, 4e-3, 1e-2, 1e-4, 4e-4]).tolist()}]}
fn6 = os.path.join(tempfile.mkdtemp(), "mock6.yaml")
with open(fn6, "w") as f:
    yaml.safe_dump(mock6, f)
for use in (None, ["qiso_sf", "qap_sf", "qiso_bao", "qap_bao"]):
    info = {"theory": {"camb": {"extra_args": {"num_massive_neutrinos": 1}}},
            "likelihood": {FIT: {"python_path": FILE, "data_file": fn6, "p_detg": 1.0, "use": use}},
            "params": dict(FID, tau=0.0544, beta_detg={"prior": {"min": -1, "max": 0.99}})}
    m = get_model(info)
    L = m.likelihood[FIT]
    ll0 = m.loglikes({"beta_detg": 0.0})[0][0]
    ll3 = m.loglikes({"beta_detg": 0.3})[0][0]
    has_df = "df" in L.use
    good = (abs(ll0) < 1e-3) and ((ll3 < -1) if has_df else (abs(ll3 - ll0) < 1e-10))
    print(f"[4] use={L.use}: logL(beta=0)={ll0:.1e}, logL(0.3)-logL(0)={ll3 - ll0:+.3f}   "
          + ("(have df: need<0)" if has_df else "( no df: need=0)"))
    ok &= good

print("\nall pass" if ok else "\n!! 有檢查沒通過")
