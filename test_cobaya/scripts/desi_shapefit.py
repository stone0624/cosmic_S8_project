'''
1. growth model: "detg" → 只乘在 df 上 (line144), m、qpar、qper、qiso、qap 不受影響
2. growth model: "none" → LCDM
'''

import numpy as np
import yaml
from cobaya.likelihood import Likelihood


def _base(name):
    """qiso_sf、qiso_bao → qiso: ShapeFit 與 BAO 的 q 是同一個理論量"""
    for suf in ("_sf", "_bao"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _get_f_m(pk_dd_interpolator, pknow_dd_interpolator, pk_tt_interpolator, s=1.):
    kp = 0.03  # pivot k in fiducial coordinates
    kp = kp / s
    dk = 1e-2
    k = kp * np.array([1. - dk, 1. + dk])
    pknow_dd = pknow_dd_interpolator(k)
    m = np.diff(np.log(pknow_dd), axis=0)[0] / np.diff(np.log(k))[0]
    Ap = 1. / s**3 * pk_dd_interpolator(kp)
    f = pk_tt_interpolator.sigma8() / pk_dd_interpolator.sigma8()
    f_sqrt_Ap = f * Ap**0.5
    return dict(m=m, f=f, Ap=Ap, f_sqrt_Ap=f_sqrt_Ap)


class DESIShapeFit(Likelihood):
    data_file: str = None
    growth_model: str = "detg"          # "detg" 或 "none"（ΛCDM）
    p_detg: float = 1.0                 # 必須與 ACT / HSC / CAMB_DETG 一致
    use: list = None                    # None = params_order
    k_max: float = 10.0                 # Pk_grid 的 k_max [1/Mpc]
    verbose_predictions: bool = False

    # ------------------------------------------------------------------ data、fiducial
    def initialize(self):
        from cosmoprimo.fiducial import DESI
        from cosmoprimo import PowerSpectrumBAOFilter
        if self.data_file is None:
            raise ValueError("DESIShapeFit: 請設定 data_file")
        with open(self.data_file) as f:
            d = yaml.safe_load(f)
        self.order = list(d["params_order"])
        if self.use is None:
            self.use = list(self.order)
        missing = [u for u in self.use if u not in self.order]
        if missing:
            raise ValueError(f"use 中的 {missing} 不在 params_order {self.order} 裡")
        known = {"qpar", "qper", "qiso", "qap", "df", "dm"}
        if not {_base(u) for u in self.use} <= known:
            raise ValueError(f"use 只能包含 {sorted(known)}（可加 _sf / _bao）")
        idx = [self.order.index(u) for u in self.use]

        self.tracers = []
        for t in d["tracers"]:
            mean = np.asarray(t["mean"], float)
            cov = np.asarray(t["cov"], float)
            if mean.shape != (len(self.order),) or cov.shape != (len(self.order),) * 2:
                raise ValueError(f"{t['name']}：mean / cov 維度與 params_order 不符")
            if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(cov)):
                raise ValueError(f"{t['name']}：資料含 null 或 nan")
            sub = cov[np.ix_(idx, idx)]                       # 高斯的邊際化 = 取子協方差
            self.tracers.append(dict(name=t["name"], z=float(t["z_eff"]), mean=mean[idx], icov=np.linalg.inv(sub)))
        self.z = [t["z"] for t in self.tracers]
        self.zs = np.array(self.z)

        # 官方 fiducial
        self.fiducial = DESI(engine="camb")
        fo = self.fiducial.get_fourier()
        pk_dd = fo.pk_interpolator(of="delta_cb").to_1d(z=self.z)
        pk_tt = fo.pk_interpolator(of="theta_cb").to_1d(z=self.z)
        self._filter = PowerSpectrumBAOFilter(pk_dd, engine="peakaverage", cosmo=self.fiducial, cosmo_fid=self.fiducial)
        self._filter(pk_dd, cosmo=self.fiducial)
        pknow_dd = self._filter.smooth_pk_interpolator()
        self.fid = _get_f_m(pk_dd, pknow_dd, pk_tt)

        self.p = None if self.growth_model == "none" else float(self.p_detg)
        self.log.info("DESI ShapeFit v3: %s, use %s, growth=%s",
                      ", ".join(f"{t['name']}@{t['z']:.3f}" for t in self.tracers), self.use,
                      "LCDM" if self.p is None else f"DETG p={self.p:g}")

    def get_requirements(self):
        req = {"angular_diameter_distance": {"z": self.zs}, "Hubble": {"z": np.concatenate([[0.0], self.zs])},
               "rdrag": None, "omegam": None,
               "Pk_grid": {"nonlinear": False, "z": self.zs, "k_max": self.k_max,
                           "vars_pairs": [("delta_nonu", "delta_nonu"), ("v_newtonian_cdm", "v_newtonian_cdm"),
                                          ("v_newtonian_cdm", "v_newtonian_baryon"),
                                          ("v_newtonian_baryon", "v_newtonian_baryon")]}}
        for name in ["Omega_b", "Omega_cdm", "Omega_nu_massive"]:
            req[name] = {"z": [0.0]}
        if self.p is not None:
            req["beta_detg"] = None
        return req

    # ------------------------------------------------------------------ 理論預測
    def _template_from_provider(self):
        """官方 set_template()（照抄；只把 self._template 換成區域變數）"""
        from cosmoprimo import PowerSpectrumInterpolator1D, Cosmology
        P = self.provider
        h = np.squeeze(P.get_Hubble(0.0)) / 100.0

        def pk_grid(*var_pair):
            k, z, pk = P.get_Pk_grid(var_pair=var_pair, nonlinear=False)
            iz = np.concatenate([np.flatnonzero(np.isclose(z, zz)) for zz in self.z])
            return k / h, pk.T[..., iz] * h**3

        k, pk = pk_grid("delta_nonu", "delta_nonu")
        pk_dd = PowerSpectrumInterpolator1D(k, pk)
        Omega_b = np.squeeze(P.get_Omega_b(z=0.0))
        Omega_cdm = np.squeeze(P.get_Omega_cdm(z=0.0))
        Omega_ncdm = np.squeeze(P.get_Omega_nu_massive(z=0.0))
        cosmo = Cosmology(n_s=P.get_param("ns"), Omega_b=Omega_b, Omega_cdm=Omega_cdm,
                          Omega_ncdm=Omega_ncdm, H0=100.0 * h)
        cosmo.rs_drag = P.get_param("rdrag") * h
        self._filter(pk_dd, cosmo=cosmo)
        pknow_dd = self._filter.smooth_pk_interpolator()
        fb = Omega_b / (Omega_cdm + Omega_b)
        pk = (fb**2 * pk_grid("v_newtonian_baryon", "v_newtonian_baryon")[-1]
              + 2 * fb * (1.0 - fb) * pk_grid("v_newtonian_baryon", "v_newtonian_cdm")[-1]
              + (1.0 - fb)**2 * pk_grid("v_newtonian_cdm", "v_newtonian_cdm")[-1])
        pk_tt = PowerSpectrumInterpolator1D(k, pk)
        s = (P.get_param("rdrag") * h) / self.fiducial.rs_drag
        return _get_f_m(pk_dd, pknow_dd, pk_tt, s=s)

    def predictions(self):
        P = self.provider
        sf = self._template_from_provider()
        rdrag = P.get_param("rdrag")
        fid = self.fiducial
        # 官方 get_flattheory
        apar = np.squeeze(1.0 / (P.get_Hubble(self.zs, units="km/s/Mpc") / 100.0) / rdrag
                          / (1.0 / fid.efunc(self.zs) / fid.rs_drag))
        aper = np.squeeze(P.get_angular_diameter_distance(self.zs) / rdrag
                          / (fid.angular_diameter_distance(self.zs) / fid.rs_drag))
        df = sf["f_sqrt_Ap"] / self.fid["f_sqrt_Ap"]
        dm = sf["m"] - self.fid["m"]

        if self.p is not None:                                # DETG：只乘在 df 上
            beta, om = P.get_param("beta_detg"), P.get_param("omegam")
            x = 1.0 / (om * (1 + self.zs) ** 3 + 1 - om)
            alpha = 1.0 - beta * x ** self.p
            if np.any(alpha <= 0):
                return None
            om_z = om * (1 + self.zs) ** 3 * x
            f_l = sf["f"]
            f_d = f_l - 1.5 * beta * self.p * om_z * x ** self.p / alpha
            df = df * np.sqrt(alpha) * f_d / f_l

        return dict(qpar=apar, qper=aper, qiso=apar ** (1 / 3) * aper ** (2 / 3), qap=apar / aper, df=df, dm=dm)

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
                self.log.info("%-6s " + " ".join(f"{u}={v:.4f}" for u, v in zip(self.use, th)), t["name"])
        return -0.5 * chi2