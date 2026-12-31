import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import io
import re
from scipy.optimize import least_squares
from scipy import stats
import requests
from numpy import sqrt

@st.cache_data(ttl=3600)
def get_drive_file(file_id: str) -> bytes:
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    return r.content

def C_complex(Ci, Cp, Kd, cfac):
    return 0.5 * (Ci + Cp * cfac - np.sqrt(-4 * Ci * Cp * cfac + (-Ci - Cp * cfac - Kd) ** 2) + Kd)

def P_bound(Ci, Cp, Kd, cfac):
    return C_complex(Ci, Cp, Kd, cfac) / (Cp * cfac)

def model_formula(Ci, Cp, Kd, Af, Ab, cfac, idx):
    pb = P_bound(Ci, Cp, Kd, cfac)
    return Af[idx] * (1 - pb) + Ab[idx] * pb

def resid(p, Ci, Cp, ix, y, n, accurate):
    Kd = p[0]
    Af = p[1:1 + n]
    Ab = p[1 + n:1 + 2 * n]
    cfac = p[1 + 2 * n] if accurate == False else 1.0
    return model_formula(Ci, Cp, Kd, Af, Ab, cfac, ix) - y

def tex(v):
    m, e = f"{v:.4g}".split("e") if "e" in f"{v:.4g}" else (f"{v:.4g}", None)
    return m if e is None else rf"{m}\times 10^{{{int(e)}}}"

def to_float(s):
    try:
        v = float(s)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None

def kd_guess(data, idx, name, steepest="max"):
    g = data[data["idx"] == idx]
    dFP = np.r_[0, np.diff(g["FP"].to_numpy())]
    dlog = np.r_[1, np.diff(np.log10(g[name].to_numpy()))]
    slope_log = dFP / dlog
    pick = np.argmax if steepest == "max" else np.argmin
    K_d_guess = g[name].to_numpy()[pick(slope_log)]

    return K_d_guess

def simple_dose_curve(p, C_competitor, y, idx):
    bottom, top = p[0], p[1]
    ic50 = p[2:]
    return bottom + (top-bottom)/(1+(C_competitor/ic50[idx])) - y

def competitive_curve(p, K_d, Ccompetitor, Cpeptide, Cintegrin, idx, accurate, y):
    Ab = p[0]
    Af = p[1]
    if accurate:
        integrin_correction_factor = 1
        K_d_competitor = p[2:]
    else:
        integrin_correction_factor = p[2]
        K_d_competitor = p[3:]

    expression = 1/(4*Cpeptide)*Ab*(-Ccompetitor + 2*K_d - K_d_competitor[idx] + 2*Cpeptide + Cintegrin*integrin_correction_factor + sqrt(Ccompetitor**2 + 2*Ccompetitor*K_d_competitor[idx] + K_d_competitor[idx]**2 - 2*Ccompetitor*Cintegrin*integrin_correction_factor + 2*K_d_competitor[idx]*Cintegrin*integrin_correction_factor + (Cintegrin*integrin_correction_factor)**2) - sqrt(8*Cpeptide*(Ccompetitor + K_d_competitor[idx] - Cintegrin*integrin_correction_factor - sqrt(Ccompetitor**2 + 2*Ccompetitor*K_d_competitor[idx] + K_d_competitor[idx]**2 - 2*Ccompetitor*Cintegrin*integrin_correction_factor + 2*K_d_competitor[idx]*Cintegrin*integrin_correction_factor + (Cintegrin*integrin_correction_factor)**2))+(Ccompetitor - 2*K_d + K_d_competitor[idx] - 2*Cpeptide - Cintegrin*integrin_correction_factor - sqrt(Ccompetitor**2 + 2*Ccompetitor*K_d_competitor[idx] + K_d_competitor[idx]**2 - 2*Ccompetitor*Cintegrin*integrin_correction_factor + 2*K_d_competitor[idx]*Cintegrin*integrin_correction_factor + (Cintegrin*integrin_correction_factor)**2))**2)) + 1/(Cpeptide)*Af*(Ccompetitor/4 - K_d/2 + K_d_competitor[idx]/4 + Cpeptide/2 - Cintegrin*integrin_correction_factor/4 - 1/4*sqrt(Ccompetitor**2 + 2*Ccompetitor*K_d_competitor[idx] + K_d_competitor[idx]**2 - 2*Ccompetitor*Cintegrin*integrin_correction_factor + 2*K_d_competitor[idx]*Cintegrin*integrin_correction_factor + (Cintegrin*integrin_correction_factor)**2)+1/4*sqrt(8*Cpeptide*(Ccompetitor + K_d_competitor[idx] - Cintegrin*integrin_correction_factor - sqrt(Ccompetitor**2 + 2*Ccompetitor*K_d_competitor[idx] + K_d_competitor[idx]**2 - 2*Ccompetitor*Cintegrin*integrin_correction_factor + 2*K_d_competitor[idx]*Cintegrin*integrin_correction_factor + (Cintegrin*integrin_correction_factor)**2)) + (Ccompetitor - 2*K_d + K_d_competitor[idx] - 2*Cpeptide - Cintegrin*integrin_correction_factor - sqrt(Ccompetitor**2 + 2*Ccompetitor*K_d_competitor[idx] + K_d_competitor[idx]**2 - 2*Ccompetitor*Cintegrin*integrin_correction_factor + 2*K_d_competitor[idx]*Cintegrin*integrin_correction_factor + (Cintegrin*integrin_correction_factor)**2))**2))
    return expression - y

def set_latex_font():
    st.markdown("""
    <style>
    @import url('https://cdn.jsdelivr.net/gh/dreampulse/computer-modern-web-font@master/fonts.css');
    .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
    .stApp button, .stApp table, .stApp th, .stApp td,
    [data-testid="stSidebar"] * :not(span[data-testid="stIconMaterial"]) {
        font-family: 'Computer Modern Serif', serif !important;
    }
    hr { margin: 0.25rem 0 !important; }
    [data-testid="stElementContainer"]:has(hr),
    [data-testid="stMarkdown"]:has(hr) { margin: -0.1rem 0 !important; }
    .st-key-comp_dl_row {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    [class*="st-key-"][class*="_dl_row"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    [class*="st-key-"][class*="_dl_row"] > div {
        width: auto !important;
        flex: 0 0 auto !important;
    }
    </style>
    """, unsafe_allow_html=True)

def sci_box(label, value, key, disabled):
    return st.text_input(label, f"{value:.4g}", key=f"{key}_{value:.4e}", disabled=disabled)

def saturation():
    st.subheader("Saturation Fitting\n")

    file=None
    c3, c4 = st.columns([8.4,1.6], vertical_alignment="center")
    try:
        file = c3.file_uploader("Input must have 3 tab-delimited columns: Integrin Concentration, Peptide Concentration, FP").getvalue().decode("utf-8") or None
    except:
        pass
    button = c4.download_button("Example", data=get_drive_file('1pX83LRyk1RqraNRrAEeIN8vmGICxQVHB'), file_name="example_saturation_binding_input.txt", mime="text/plain", icon=":material/download:")
    
    accurate = st.checkbox("Probe Concentration Accurate?", False)
    st.divider()

    if file != None:
        data = pd.read_csv(io.StringIO(file), sep="\t", header=None, names=["C.integrin", "C.peptide", "FP"])
        data["variable"] = pd.Categorical([f"{p / 1e-9:.15g}nM probe" for p in data["C.peptide"]], categories=[f"{p / 1e-9:.15g}nM probe" for p in np.sort(data["C.peptide"].unique())], ordered=True)
        data["idx"] = data["variable"].cat.codes.to_numpy()
        data = data[data["C.integrin"] != 0].sort_values(["idx", "C.integrin"]).reset_index(drop=True)
        n = len(set(data["variable"]))

        K_d_guess = kd_guess(data, 0, "C.integrin")
        
        Af0 = data.groupby("idx")["FP"].min().to_numpy()
        Ab0 = data.groupby("idx")["FP"].max().to_numpy()

        Ci = data["C.integrin"].to_numpy()
        Cp = data["C.peptide"].to_numpy()
        ix = data["idx"].to_numpy()
        y = data["FP"].to_numpy()
        
        if accurate:
            p0 = np.r_[K_d_guess, Af0, Ab0]
        else:
            p0 = np.r_[K_d_guess, Af0, Ab0, 1.0]

        s = 1e-9
        Ci_n, Cp_n = Ci / s, Cp / s
        p0_n = p0.copy()
        p0_n[0] = p0[0] / s

        fit = least_squares(resid, p0_n, args=(Ci_n, Cp_n, ix, y, n, accurate),
                            method="lm", x_scale="jac",
                            xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)

        p = fit.x
        Af_fit = p[1:1 + n]
        Ab_fit = p[1 + n:1 + 2 * n]
        cfac_fit = p[1 + 2 * n] if accurate == False else 1.0
        Kd_nM = p[0]
        npar = len(p)
        dof = len(y) - npar
        s2 = np.sum(fit.fun**2) / dof
        cov = np.linalg.pinv(fit.jac.T @ fit.jac) * s2
        se = np.sqrt(np.diag(cov))
        tval = p / se
        pval = 2 * stats.t.sf(np.abs(tval), dof)

        est = p.copy(); est[0] *= s
        se_out = se.copy(); se_out[0] *= s
        tval_out = tval

        names = [r"K_d"]
        names += ["A_f" if n == 1 else f"A_{{f{i}}}" for i in range(1, n + 1)]
        names += ["A_b" if n == 1 else f"A_{{b{i}}}" for i in range(1, n + 1)]
        if accurate == False:
            names.append(r"\text{correction factor}")

        rows = [
            rf"{nm} & {tex(e)} & {tex(sd)} & {tex(pv)}"
            for nm, e, sd, pv in zip(names, est, se_out, pval)
        ]

        plain_names = ["Kd"]
        plain_names += ["Af" if n == 1 else f"Af{i}" for i in range(1, n + 1)]
        plain_names += ["Ab" if n == 1 else f"Ab{i}" for i in range(1, n + 1)]
        if accurate == False:
            plain_names.append("correction_factor")
            
        out = pd.DataFrame({"Parameter": plain_names, "Estimate": est, "Std. error": se_out, "p-value": pval,})

        st.markdown("**Fitting Parameters**")
        st.latex(
            r"\begin{array}{lccc}\hline "
            r"\mathbf{Parameter} & \mathbf{Estimate} & \mathbf{Std.\ error} & \mathbf{\mathit{p}\text{-value}}"
            r"\\ \hline " + r"\\ ".join(rows) + r"\\ \hline \end{array}"
        )

        st.download_button("Download Table", data=out.to_csv(index=False), file_name="saturation_fit.csv", mime="text/csv")

        st.divider()

        st.markdown("**Fitting Curves**")

        peps_nM = np.sort(data["C.peptide"].unique()) / s
        labels = list(data["variable"].cat.categories)

        grid = 10 ** np.linspace(np.log10(Ci_n.min()), np.log10(Ci_n.max()), 300)

        with st.expander("Plot options", expanded=True):
            c1, c2 = st.columns(2)
            x_label = c1.text_input("*x*-axis label", "Integrin Concentration (M)", key="sat_xlabel")
            y_label = c2.text_input("*y*-axis label", "FP", key="sat_ylabel")
            title     = st.text_input("Title (leave blank for none)", "", key="sat_title") or None
            text_size = st.slider("Text size", 8, 30, 14, key="sat_textsize")
            
        colors = plt.cm.tab10.colors

        fig, ax = plt.subplots(figsize=(5, 5))
        curve_dfs = []
        for k, lab in enumerate(labels):
            m = ix == k
            ax.scatter(Ci[m], y[m], color=colors[k % 10], s=25, zorder=2)
            fp_curve = model_formula(grid, peps_nM[k], Kd_nM, Af_fit, Ab_fit, cfac_fit, k)
            ax.plot(grid * s, fp_curve, color=colors[k % 10], lw=2, label=lab, zorder=3)

            curve_dfs.append(pd.DataFrame({
                "Integrin concentration (M)": grid * s,
                "Predicted FP": fp_curve,
            }))
            
        ax.set_xscale("log")
        ax.set_xlabel(x_label, fontsize=text_size)
        ax.set_ylabel(y_label, fontsize=text_size)
        if title:
            ax.set_title(title, fontsize=text_size)
        ax.tick_params(labelsize=text_size)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
        ax.legend(loc="upper left", frameon=False, fontsize=text_size * 0.8)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=400, bbox_inches="tight")
        st.image(buf)

        svg_buf = io.BytesIO()
        fig.savefig(svg_buf, format="svg", bbox_inches="tight")

        with st.container(key="sat_dl_row"):
            st.download_button("Plot (.svg)", data=svg_buf.getvalue(), file_name="saturation_plot.svg", mime="image/svg+xml", key="sat_svg", icon=":material/download:")
            all_curves = pd.concat([df_k.assign(Probe=str(lab)) for lab, df_k in zip(labels, curve_dfs)],ignore_index=True)
            st.download_button("All Fitting Curves (.csv)", data=all_curves.to_csv(index=False), file_name="all_saturation_fitted_curves.csv", mime="text/csv", key="sat_curve_all")
            for k, (lab, df_k) in enumerate(zip(labels, curve_dfs)):
                safe = re.sub(r"[^\w\-]+", "_", str(lab))
                st.download_button(f"{lab} Fitting Curve (.csv)", data=df_k.to_csv(index=False), file_name=f"{safe}_fitted_curve.csv", mime="text/csv", key=f"sat_curve_{k}")
        plt.close(fig)

def competitive():
    st.subheader("Competitive Fitting\n")

    file = None
    c3, c4 = st.columns([8.4,1.6], vertical_alignment="center")
    try:
        file = c3.file_uploader("Input must have 3 tab-delimited columns: Competitor Concentration, FP, Competitor ID").getvalue().decode("utf-8")
    except:
        pass
    button = c4.download_button("Example", data=get_drive_file('1C80uKxInhyn38GjZBwp75kkgdIhf3d8d'), file_name="example_competitive_binding_input.txt", mime="text/plain", icon=":material/download:")

    st.markdown('All numerical inputs should be provided in E notation (e.g., 1e-8) or as a float (e.g., 0.000143)')
    c1, c2 = st.columns(2)
    Cintegrin = c1.text_input("Integrin Concentration", "")
    accurate = st.checkbox("Integrin Concentration Accurate?", False)
    Cpeptide = c2.text_input("Peptide Concentration", "")
    K_d = st.text_input("FP Probe $K_d$", "")
    st.divider()

    Ci_val, Cp_val, Kd_val = to_float(Cintegrin), to_float(Cpeptide), to_float(K_d)
    if file != None and None not in (Ci_val, Cp_val, Kd_val):
        data = pd.read_csv(io.StringIO(file), sep="\t", header=None, names=["C.competitor", "FP", "ID"])
        print(data)
        data["ID"] = pd.Categorical(data["ID"], categories=sorted(set(data["ID"])), ordered=True)
        data["idx"] = data["ID"].cat.codes.to_numpy()
        data = data[data["C.competitor"] != 0].sort_values(["idx", "C.competitor"]).reset_index(drop=True)
        n = len(set(data["ID"]))

        ic50_guess = np.array([kd_guess(data, i, "C.competitor", steepest="min") for i in range(max(data["idx"])+1)])

        dose_fit = least_squares(simple_dose_curve, np.r_[min(data['FP']), max(data['FP']), ic50_guess],
                                 args=(data['C.competitor'].to_numpy(), data['FP'].to_numpy(), data['idx'].to_numpy()),
                                 method="lm", x_scale="jac", xtol=3e-16, ftol=3e-16, gtol=3e-16, max_nfev=20000)

        s = 1e-9
        Cc_n = data['C.competitor'].to_numpy() / s
        Kd_n, Cp_n, Ci_n = Kd_val / s, Cp_val / s, Ci_val / s

        K_d_competitor_guess = (dose_fit.x[2:] / s) * Cp_n / Ci_n      # ic50 in nM -> Kd guess in nM
        Af_guess = dose_fit.x[0]
        Ab_guess = dose_fit.x[1] + Kd_n / Ci_n * (dose_fit.x[1] - dose_fit.x[0])

        Kd_guess_M = K_d_competitor_guess * s
        defaults = {"Af": Af_guess, "Ab": Ab_guess, "cf": 1.0}

        st.markdown("**Initial values**")
        st.markdown("We strongly recommend that you use the default initial values for fitting the competitor concentration curve.")
        
        with st.expander("How are the default initial values calculated?"):
            st.markdown(r"""If you don't supply initial values, they are estimated using a dose–response curve:""")
            st.markdown(r"$$\mathrm{FP} = \mathrm{bottom} + \frac{\mathrm{top}-\mathrm{bottom}}{1 + [\mathrm{Competitor}]/\mathrm{IC}_{50}}$$", text_alignment="center")
            st.markdown(r"""
                            The bottom and top parameters are shared and a separate $\mathrm{IC}_{50}$ is fitted for each competitor.

                            The starting $\mathrm{IC}_{50}$ for this pre-fit is the competitor concentration where FP falls fastest on a log scale.

                            **FP$_\mathrm{free}$** $=$ bottom of the pre-fit (the lowest plateau).

                            **FP$_\mathrm{bound}$** $=$ top $+ \frac{K_d}{[\mathrm{integrin}]}(\mathrm{top}-\mathrm{bottom})$. The top plateau is raised to account for probe that is not bound even without competitor (it uses the probe $K_d$ and the integrin concentration).

                            **$K_{d,\mathrm{competitor}}$** $= \mathrm{IC}_{50}\cdot\frac{[\mathrm{peptide}]}{[\mathrm{integrin}]}$, one value per competitor.

                            **Integrin correction factor** starts at $1$ (only fitted when the integrin concentration is marked inaccurate).
                            """)

        st.markdown("However, if you are confident in your initial values, you can click the checkbox below and provide your estimates.")
        use_custom = st.checkbox("Use custom initial values", False, key="comp_custom_init")

        ids = list(data["ID"].cat.categories)
        cols = st.columns(len(ids))
        kd_txt = [cols[i].text_input(f"$K_d$ ({lab}) (M)", f"{Kd_guess_M[i]:.4g}", key=f"init_kd_{i}_{Kd_guess_M[i]:.4e}", disabled=not use_custom) for i, lab in enumerate(ids)]
        c1, c2, c3 = st.columns(3)
        af_txt = c1.text_input("FP free", f"{defaults['Af']:.4g}", key=f"init_af_{defaults['Af']:.4e}", disabled=not use_custom)
        ab_txt = c2.text_input("FP bound", f"{defaults['Ab']:.4g}", key=f"init_ab_{defaults['Ab']:.4e}", disabled=not use_custom)
        if not accurate:
            cf_txt = c3.text_input("Integrin correction factor", "1", key="init_cf", disabled=not use_custom)

        if use_custom:
            kd_vals = [to_float(t) for t in kd_txt]
            af_val, ab_val = to_float(af_txt), to_float(ab_txt)
            cf_val = to_float(cf_txt) if not accurate else 1.0
            if None in kd_vals or af_val is None or ab_val is None or cf_val is None:
                st.warning("One or more initial values are not positive numbers. Using the automatic initial values instead.")
            else:
                K_d_competitor_guess = np.array(kd_vals) / s
                Af_guess, Ab_guess = af_val, ab_val
                cf_start = cf_val
            
        cf_start = locals().get("cf_start", 1.0)

        if accurate:
            p0 = np.r_[Ab_guess, Af_guess, K_d_competitor_guess]
        else:
            p0 = np.r_[Ab_guess, Af_guess, cf_start, K_d_competitor_guess]

        fit = least_squares(
            competitive_curve, p0,
            args=(Kd_n, Cc_n, Cp_n, Ci_n, data['idx'].to_numpy(), accurate, data['FP'].to_numpy()),
            method="lm", x_scale="jac", xtol=3e-16, ftol=3e-16, gtol=3e-16, max_nfev=20000)

        kd0 = 2 if accurate else 3
        
        p = fit.x.copy()
        y_arr = data["FP"].to_numpy()
        dof = len(y_arr) - len(p)
        s2 = np.sum(fit.fun**2) / dof
        cov = np.linalg.pinv(fit.jac.T @ fit.jac) * s2
        se = np.sqrt(np.diag(cov))
        tval = p / se
        pval = 2 * stats.t.sf(np.abs(tval), dof)

        p[kd0:] *= s
        se[kd0:] *= s
        ids = list(data["ID"].cat.categories)

        names, plain_names = [rf"K_{{d}}\ (\text{{{lab}}})" for lab in ids], [f"Kd ({lab})" for lab in ids]
        names += [r"A_b", r"A_f"]
        plain_names += ["Ab", "Af"]
        if not accurate:
            names.append(r"\text{correction factor}")
            plain_names.append("correction_factor")

        order = list(range(kd0, kd0 + len(ids))) + [0, 1]
        if not accurate:
            order.append(2)

        est_o, se_o, pval_o = p[order], se[order], pval[order]

        rows = [rf"{nm} & {tex(e)} & {tex(sd)} & {tex(pv)}" for nm, e, sd, pv in zip(names, est_o, se_o, pval_o)]

        out = pd.DataFrame({"Parameter": plain_names, "Estimate": est_o, "Std. error": se_o, "p-value": pval_o})

        st.markdown("**Fitting Parameters**")
        st.latex(
            r"\begin{array}{lccc}\hline "
            r"\mathbf{Parameter} & \mathbf{Estimate} & \mathbf{Std.\ error} & \mathbf{\mathit{p}\text{-value}}"
            r"\\ \hline " + r"\\ ".join(rows) + r"\\ \hline \end{array}"
        )
        st.download_button("Download Table", data=out.to_csv(index=False), file_name="competitive_fit.csv", mime="text/csv")

        st.divider()

        st.markdown("**Fitting Curves**")

        with st.expander("Plot options", expanded=True):
            c1, c2 = st.columns(2)
            x_label   = c1.text_input("*x*-axis label", "Competitor Concentration (M)", key="comp_xlabel")
            y_label   = c2.text_input("*y*-axis label", "FP", key="comp_ylabel")
            title     = st.text_input("Title (leave blank for none)", "", key="comp_title") or None
            text_size = st.slider("Text size", 8, 30, 14, key="comp_textsize")

        Cc_raw = data["C.competitor"].to_numpy()
        idx_arr = data["idx"].to_numpy()
        grid = 10 ** np.linspace(np.log10(Cc_n.min()), np.log10(Cc_n.max()), 300)

        colors = plt.cm.tab10.colors
        fig, ax = plt.subplots(figsize=(5, 5))
        curve_dfs = []
        for k, lab in enumerate(ids):
            m = idx_arr == k
            ax.scatter(Cc_raw[m], y_arr[m], color=colors[k % 10], s=25, zorder=2)

            fp_curve = competitive_curve(fit.x, Kd_n, grid, Cp_n, Ci_n, np.full(grid.shape, k), accurate, np.zeros_like(grid))
            ax.plot(grid * s, fp_curve, color=colors[k % 10], lw=2, label=lab, zorder=3)

            curve_dfs.append(pd.DataFrame({
                "Competitor concentration (M)": grid * s,
                "Predicted FP": fp_curve,
            }))

        ax.set_xscale("log")
        ax.set_xlabel(x_label, fontsize=text_size)
        ax.set_ylabel(y_label, fontsize=text_size)
        if title:
            ax.set_title(title, fontsize=text_size)
        ax.tick_params(labelsize=text_size)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
        ax.legend(loc="upper right", frameon=False, fontsize=text_size * 0.8)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=400, bbox_inches="tight")
        st.image(buf)

        svg_buf = io.BytesIO()
        fig.savefig(svg_buf, format="svg", bbox_inches="tight")

        with st.container(key="comp_dl_row"):
            st.download_button("Plot (.svg)", data=svg_buf.getvalue(), file_name="competitive_plot.svg", mime="image/svg+xml", key="comp_svg", icon=":material/download:")
            all_curves = pd.concat([df_k.assign(Competitor=str(lab)) for lab, df_k in zip(ids, curve_dfs)],ignore_index=True)
            st.download_button("All Fitting Curves (.csv)", data=all_curves.to_csv(index=False), file_name="all_competitive_fitted_curves.csv", mime="text/csv", key="comp_curve_all")
            for k, (lab, df_k) in enumerate(zip(ids, curve_dfs)):
                safe = re.sub(r"[^\w\-]+", "_", str(lab))
                st.download_button(f"{lab} Fitting Curve (.csv)", data=df_k.to_csv(index=False), file_name=f"{safe}_fitted_curve.csv", mime="text/csv", key=f"comp_curve_{k}")
        plt.close(fig)
    elif file is not None:
        st.info("Enter valid numbers for the integrin concentration, peptide concentration and $K_d$ to run the fit.")

def main():
    set_latex_font()
    st.title("FP Data Fitting Site\n")
    st.divider()

    tab_sat, tab_comp = st.tabs(["Saturation Fitting", "Competitive Fitting"])
    with tab_sat:
        saturation()
    with tab_comp:
        competitive()

    return 0

main()
