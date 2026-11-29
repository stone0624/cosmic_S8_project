"""
theory predictions (for each tracer, z = z_eff)  DETG bg = LCDM
  q_par = [D_H(z)/r_d] / [D_H/r_d]_fid           D_H = c/H(z)          
  q_perp = [D_M(z)/r_d] / [D_M/r_d]_fid          D_M = (1+z) D_A(z)
  
  df = [f_sqrt(A_p)](z) / [f_sqrt(A_p)]_fid(z)       (DESI official: cosmodesi/desi-kp-cosmological-likelihoods  dr1/cobaya/desi_shapefit_bao_all.py 的 _get_f_m)
    A_p = P_cb(k_p / s) / s^3   （單位 h_fid 制），s = r_d/r_d_fid，k_p = 0.03 h_fid/Mpc
       → 物理單位：A_p = P_cb(k = 0.03 h_fid / s  Mpc^-1) * (h_fid / s)^3
  
  dm = P(k) 形狀的斜率 → 預設邊際化（從協方差刪掉該行列, DETG 不改變形狀, m 沒有 beta 的資訊）
  
  sigma_s8 = sigma(R), R = (8/h_fid Mpc) * r_d/r_d_fid
  
DETG 只進入 df (growth_model.py):
  alpha(z) = 1 - beta x^p,   x = Omega_DE(z)/Omega_DE(0) = 1/E^2(z)
  sigma_s8^DETG = sqrt(alpha) sigma_s8^LCDM
  f^DETG = f^LCDM - 1.5 beta p Omega_m(z) x^p / alpha
  → df^DETG = df^LCDM * sqrt(alpha) * f^DETG / f^LCDM
DETG 不依賴尺度，乘法因子與 DESI 對振幅的確切定義 (sigma_s8 或 A_p^1/2) 無關。

LCDM 部分 (f, sigma_R, distance, r_d) 全部由 CAMB 的線性量提供
CAMB_DETG 只改非線性 P(k)，線性量不受影響。
"""
import numpy as np
import yaml
from cobaya.likelihood import Likelihood

C_KMS = 299792.458

def _base(name):
    """qiso_sf、qiso_bao → qiso：ShapeFit 與 BAO 的 q 是同一個理論量"""
    for suf in ("_sf", "_bao"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name

class DESIShapeFit(Likelihood):
    data_file: str = None
    growth_model: str = "detg"          # "detg" or "none" (LCDM)
    p_detg: float = 1.0                 # = ACT / HSC / CAMB HMCode_DETG_p 
    use: list = None                    # None = params_order 去掉 dm
    verbose_predictions: bool = False   # True: test

    # ------------------------------------------------------------------ read data
    def initialize(self):
        if self.data_file is None:
            raise ValueError("DESIShapeFit: setting data_file")
        with open(self.data_file) as f:
            d = yaml.safe_load(f)
        self.order = list(d["params_order"])
        known = {"qpar", "qper", "qiso", "qap", "df", "dm"}
        if self.use is None:
            self.use = [u for u in self.order if u != "dm"]
        if any(_base(u) == "dm" for u in self.use):
            raise ValueError("dm (shape) have no theory predictions / DETG didn't implement shape changes / please marginalize (not put in use)")
        if not {_base(u) for u in self.order} <= known or not {_base(u) for u in self.use} <= known:
            raise ValueError(f"params_order / use can only contain {sorted(known)} (optionally with _sf / _bao suffix)")
        missing = [u for u in self.use if u not in self.order]
        if missing:
            raise ValueError(f"use 中的 {missing} doesn't appear in params_order {self.order}")
        idx = [self.order.index(u) for u in self.use]

        self.tracers = []
        for t in d["tracers"]:
            mean = np.asarray(t["mean"], float)
            cov = np.asarray(t["cov"], float)
            if mean.shape != (len(self.order),) or cov.shape != (len(self.order),) * 2:
                raise ValueError(f"{t['name']}: mean / cov 's dimensions don't match params_order {self.order}")
            if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(cov)):
                raise ValueError(f"{t['name']}: data contains null or nan values")
            sub = cov[np.ix_(idx, idx)]                  # 高斯的邊際化 = 取子協方差
            self.tracers.append(dict(name=t["name"], z=float(t["z_eff"]), mean=mean[idx],
                                     icov=np.linalg.inv(sub)))
        self.zs = np.array([t["z"] for t in self.tracers])

        fid = d["fiducial"]
        self.h_fid = fid["H0"] / 100.0
        self.kp_fid = 0.03 * self.h_fid          # 樞紐波數 k_p = 0.03 h_fid/Mpc，換成 1/Mpc
        self.fid = self._fiducial(fid)

        self.p = None if self.growth_model == "none" else float(self.p_detg)
        self.log.info("DESI ShapeFit: %s, use %s (others marginalized), growth=%s",
                      ", ".join(f"{t['name']}@{t['z']:.3f}" for t in self.tracers), self.use,
                      "LCDM" if self.p is None else f"DETG p={self.p:g}")
        for i, t in enumerate(self.tracers):
            self.log.info("  fid %-8s DH/rd=%.4f DM/rd=%.4f f=%.4f A_p=%.4e f*sqrt(A_p)=%.4e",
                          t["name"], self.fid["DH_rd"][i], self.fid["DM_rd"][i], self.fid["f"][i],
                          self.fid["Ap"][i], self.fid["f"][i] * np.sqrt(self.fid["Ap"][i]))

    def _fiducial(self, fid):
        """用 camb 直接算 fiducial 的 D_H/r_d、D_M/r_d、f、A_p（s = 1 時 A_p = P_cb(k_p) * h_fid^3）"""
        import camb
        pars = camb.CAMBparams()
        pars.set_cosmology(H0=fid["H0"], ombh2=fid["ombh2"], omch2=fid["omch2"], mnu=fid["mnu"],
                           nnu=fid["nnu"], num_massive_neutrinos=fid.get("num_massive_neutrinos", 1),
                           tau=fid.get("tau", 0.0544))
        pars.InitPower.set_params(As=fid["As"], ns=fid["ns"])
        pars.set_matter_power(redshifts=sorted(set(self.zs.tolist()) | {0.0}, reverse=True), kmax=10.0)
        res = camb.get_results(pars)
        zt = np.array(res.Params.Transfer.PK_redshifts[:res.Params.Transfer.PK_num_redshifts])
        order = [int(np.argmin(np.abs(zt - z))) for z in self.zs]
        s8z = res.get_sigma8()[order]
        fs8z = res.get_fsigma8()[order]
        PK = res.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False,
                                               var1="delta_nonu", var2="delta_nonu")   # cb 線性 P(k)，單位 Mpc^3、k 用 1/Mpc
        Ap = np.array([PK.P(z, self.kp_fid) for z in self.zs]) * self.h_fid ** 3
        rd = res.get_derived_params()["rdrag"]
        H = np.array([res.hubble_parameter(z) for z in self.zs])
        DM = res.comoving_radial_distance(self.zs)                    # flat = (1+z) D_A(z)
        return dict(rd=rd, DH_rd=C_KMS / H / rd, DM_rd=DM / rd, f=fs8z / s8z, Ap=Ap)

    # ------------------------------------------------------------------ cobaya
    def get_requirements(self):
        req = {"Hubble": {"z": self.zs},
               "angular_diameter_distance": {"z": self.zs},
               "rdrag": None,
               "fsigma8": {"z": self.zs},
               "sigma8_z": {"z": self.zs},
               # A_p 只需要 k ≈ 0.02 /Mpc 附近的線性 cb 功率譜
               "Pk_interpolator": {"z": self.zs, "k_max": 1.0, "nonlinear": False,
                                   "vars_pairs": [("delta_nonu", "delta_nonu")]},
               "omegam": None}
        if self.p is not None:
            req["beta_detg"] = None
        return req

    def predictions(self):
        P = self.provider
        rd = P.get_param("rdrag")
        DH_rd = C_KMS / P.get_Hubble(self.zs) / rd
        DM_rd = (1.0 + self.zs) * P.get_angular_diameter_distance(self.zs) / rd
        f_l = P.get_fsigma8(self.zs) / P.get_sigma8_z(self.zs)

        # A_p（官方定義）：s = r_d/r_d_fid；k = k_p/s，振幅乘 (h_fid/s)^3 換成固定的 fid 單位
        s = rd / self.fid["rd"]
        PK = P.get_Pk_interpolator(("delta_nonu", "delta_nonu"), nonlinear=False)   # cobaya：k 單位 1/Mpc、P 單位 Mpc^3
        k_phys = self.kp_fid / s                                                     # 1/Mpc
        Ap = np.array([PK.P(z, k_phys) for z in self.zs]) * (self.h_fid / s) ** 3

        fac = np.ones_like(self.zs)
        if self.p is not None:
            beta, om = P.get_param("beta_detg"), P.get_param("omegam")
            x = 1.0 / (om * (1 + self.zs) ** 3 + 1 - om)
            alpha = 1.0 - beta * x ** self.p
            if np.any(alpha <= 0):
                return None
            om_z = om * (1 + self.zs) ** 3 * x
            f_d = f_l - 1.5 * beta * self.p * om_z * x ** self.p / alpha
            fac = np.sqrt(alpha) * f_d / f_l

        qpar = DH_rd / self.fid["DH_rd"]
        qper = DM_rd / self.fid["DM_rd"]
        df = fac * f_l * np.sqrt(Ap) / (self.fid["f"] * np.sqrt(self.fid["Ap"]))
        return dict(qpar=qpar, qper=qper, qiso=(qpar * qper ** 2) ** (1 / 3), qap=qpar / qper, df=df)

    def logp(self, **params_values):
        pr = self.predictions()
        if pr is None:
            return -np.inf
        chi2 = 0.0
        for i, t in enumerate(self.tracers):
            th = np.array([pr[_base(u)][i] for u in self.use])
            r = th - t["mean"]
            chi2 += r @ t["icov"] @ r
            if self.verbose_predictions:
                self.log.info("%-8s " + " ".join(f"{u}={v:.4f}" for u, v in zip(self.use, th)), t["name"])
        return -0.5 * chi2
