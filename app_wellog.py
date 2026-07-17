import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Synthetic Shear Sonic Log Generator", layout="wide")

st.markdown("""
<style>
h1 {font-weight: 600;}
.subtitle {color: #6b6b6b; font-size: 0.95rem; margin-top: -0.6rem;}
div[data-testid="stMetricValue"] {font-size: 1.25rem;}
</style>
""", unsafe_allow_html=True)

st.title("Synthetic Shear Sonic (DTS) Log Generator")
st.markdown(
    '<p class="subtitle">Generates a shear sonic log from compressional sonic data using a '
    'field-recalibrated Castagna relationship, validated against real measured DTS on 13 wells '
    'and applied to 8 wells where shear sonic was never logged.</p>',
    unsafe_allow_html=True
)
st.divider()

CASTAGNA_ORIGINAL_SLOPE = 0.862
CASTAGNA_ORIGINAL_INTERCEPT = -1.172

@st.cache_data
def load_all_wells():
    df = pd.read_csv("all_wells_combined.csv")
    df = df.drop(columns=[c for c in ["Unnamed: 0", "DEPT"] if c in df.columns])
    return df

@st.cache_resource
def fit_final_model():
    df = pd.read_csv("dts_model_ready.csv")
    df["Vp_kms"] = 304.8 / df["DTC"]
    df["Vs_kms"] = 304.8 / df["DTS"]
    model = LinearRegression().fit(df[["Vp_kms"]], df["Vs_kms"])
    return model

all_wells = load_all_wells()
final_model = fit_final_model()

LABELED_WELLS = ['15/9-23', '16/2-7', '16/7-6', '25/10-10', '25/10-9', '25/11-24',
                  '31/2-21 S', '34/3-2 S', '34/3-3 A', '34/6-1 S', '35/6-2 S', '35/9-7', '35/9-8']

def add_synthetic_dts(df):
    """Adds a synthetic DTS column wherever DTC is available, using the final recalibrated model."""
    df = df.copy()
    has_dtc = df["DTC"].notna()
    vp = 304.8 / df.loc[has_dtc, "DTC"]
    vs_pred = final_model.predict(vp.values.reshape(-1, 1))
    df.loc[has_dtc, "DTS_synthetic"] = 304.8 / vs_pred
    return df

def poisson_ratio(vp, vs):
    ratio_sq = (vp / vs) ** 2
    return (ratio_sq - 2) / (2 * (ratio_sq - 1))

with st.sidebar:
    st.subheader("Final Model")
    st.metric("Recalibrated slope", f"{final_model.coef_[0]:.4f}")
    st.metric("Recalibrated intercept", f"{final_model.intercept_:.4f}")
    st.caption(
        f"Compare to Castagna's original published coefficients: slope={CASTAGNA_ORIGINAL_SLOPE}, "
        f"intercept={CASTAGNA_ORIGINAL_INTERCEPT}. The difference reflects this field's own rock, "
        "not an error in Castagna's original work -- his coefficients were calibrated on a "
        "different basin entirely."
    )
    st.divider()
    st.subheader("Validation Summary")
    st.metric("Fixed Castagna MAE", "27.08 us/ft")
    st.metric("Recalibrated MAE (final model)", "17.36 us/ft")
    st.metric("Multivariate MAE (rejected)", "17.05 us/ft")
    st.caption(
        "Adding 7 additional logs (GR, RHOB, NPHI, PEF, CALI, resistivity) improved accuracy by "
        "under 2 percent, confirming the Vp-Vs relationship is fundamentally governed by two "
        "variables at this field. Added complexity was tested and deliberately not adopted."
    )
    st.divider()
    st.subheader("Scope")
    st.markdown(
        "This tool deliberately does not use a trained classifier or neural network. Diagnosis "
        "and generation are based on a physically grounded, field-calibrated linear relationship, "
        "validated with strict leave-one-well-out testing."
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Well Log Viewer", "Synthetic DTS Generation", "Model Validation",
    "Petrophysics Reference", "Data Export"
])

# ================= TAB 1: WELL LOG VIEWER =================
with tab1:
    st.markdown(
        "A standard multi-track log display. Select any well to view its logs against depth, "
        "in the same layout format used throughout the industry for well log interpretation."
    )

    all_well_names = sorted(all_wells["WELL"].unique())
    selected_well = st.selectbox("Select well", all_well_names, key="viewer_well")
    is_labeled = selected_well in LABELED_WELLS

    well_data = all_wells[all_wells["WELL"] == selected_well].sort_values("DEPTH_MD")
    well_data = add_synthetic_dts(well_data)

    depth_min, depth_max = float(well_data["DEPTH_MD"].min()), float(well_data["DEPTH_MD"].max())
    depth_range = st.slider("Depth range (m)", depth_min, depth_max, (depth_min, depth_max))
    plot_data = well_data[(well_data["DEPTH_MD"] >= depth_range[0]) & (well_data["DEPTH_MD"] <= depth_range[1])]

    if is_labeled:
        st.success(f"{selected_well} has real measured DTS -- synthetic DTS shown alongside it for direct comparison.")
    else:
        st.info(f"{selected_well} has no measured DTS on record -- the sonic track shows synthetic DTS only.")

    fig, axes = plt.subplots(1, 4, figsize=(14, 9), sharey=True)

    ax = axes[0]
    ax.plot(plot_data["GR"], plot_data["DEPTH_MD"], color="#3bc97a", linewidth=0.7)
    ax.set_xlabel("GR (API)")
    ax.set_title("Gamma Ray")
    ax.invert_yaxis()
    ax.set_ylabel("Depth MD (m)")

    ax = axes[1]
    ax.plot(plot_data["RDEP"], plot_data["DEPTH_MD"], color="#c93b3b", linewidth=0.7, label="RDEP")
    ax.plot(plot_data["RMED"], plot_data["DEPTH_MD"], color="#e8a33b", linewidth=0.7, label="RMED")
    ax.set_xscale("log")
    ax.set_xlabel("Resistivity (ohm.m)")
    ax.set_title("Resistivity")
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.plot(plot_data["RHOB"], plot_data["DEPTH_MD"], color="#c93b3b", linewidth=0.7, label="RHOB")
    ax2 = ax.twiny()
    ax2.plot(plot_data["NPHI"], plot_data["DEPTH_MD"], color="#3b7ac9", linewidth=0.7, label="NPHI")
    ax2.invert_xaxis()
    ax.set_xlabel("RHOB (g/cc)", color="#c93b3b")
    ax2.set_xlabel("NPHI (frac)", color="#3b7ac9")
    ax.set_title("Density-Neutron")

    ax = axes[3]
    ax.plot(plot_data["DTC"], plot_data["DEPTH_MD"], color="#3b7ac9", linewidth=0.7, label="DTC (measured)")
    if is_labeled:
        ax.plot(plot_data["DTS"], plot_data["DEPTH_MD"], color="#333333", linewidth=0.7, label="DTS (measured)")
    ax.plot(plot_data["DTS_synthetic"], plot_data["DEPTH_MD"], color="#c93b3b", linewidth=0.7,
            linestyle="--", label="DTS (synthetic)")
    ax.set_xlabel("Slowness (us/ft)")
    ax.set_title("Sonic")
    ax.legend(fontsize=7)

    plt.tight_layout()
    st.pyplot(fig)

# ================= TAB 2: SYNTHETIC DTS GENERATION =================
with tab2:
    st.markdown(
        "Shows the underlying Vp-Vs relationship for a selected well, and two derived "
        "geomechanical properties computed directly from the compressional and (measured or "
        "synthetic) shear sonic logs."
    )
    selected_well2 = st.selectbox("Select well", all_well_names, key="gen_well")
    is_labeled2 = selected_well2 in LABELED_WELLS

    well_data2 = all_wells[all_wells["WELL"] == selected_well2].sort_values("DEPTH_MD")
    well_data2 = add_synthetic_dts(well_data2)
    well_data2 = well_data2.dropna(subset=["DTC"])
    well_data2["Vp_kms"] = 304.8 / well_data2["DTC"]
    well_data2["Vs_synthetic_kms"] = 304.8 / well_data2["DTS_synthetic"]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Vp-Vs relationship for this well**")
        fig, ax = plt.subplots(figsize=(6, 5))
        vp_range = np.linspace(well_data2["Vp_kms"].min(), well_data2["Vp_kms"].max(), 50)
        if is_labeled2:
            vs_true = 304.8 / well_data2["DTS"]
            ax.scatter(well_data2["Vp_kms"], vs_true, s=3, alpha=0.3, color="#999999", label="Measured Vs")
        ax.plot(vp_range, final_model.predict(vp_range.reshape(-1, 1)), color="#c93b3b",
                linewidth=2, label="Recalibrated model (this field)")
        ax.plot(vp_range, CASTAGNA_ORIGINAL_SLOPE * vp_range + CASTAGNA_ORIGINAL_INTERCEPT,
                color="#3b7ac9", linewidth=1.3, linestyle="--", label="Castagna original")
        ax.set_xlabel("Vp (km/s)")
        ax.set_ylabel("Vs (km/s)")
        ax.legend(fontsize=8)
        st.pyplot(fig)
        st.caption(
            "The gap between the two lines is exactly why the fixed literature equation "
            "underperformed: this field's rock genuinely has a different Vp-Vs relationship than "
            "the basin Castagna's original coefficients were built from."
        )

    with col2:
        st.markdown("**Derived geomechanical properties**")
        well_data2["vp_vs_ratio"] = well_data2["Vp_kms"] / well_data2["Vs_synthetic_kms"]
        well_data2["poisson_ratio"] = poisson_ratio(well_data2["Vp_kms"], well_data2["Vs_synthetic_kms"])

        avg_vpvs = well_data2["vp_vs_ratio"].mean()
        avg_poisson = well_data2["poisson_ratio"].mean()

        st.metric("Average Vp/Vs ratio", f"{avg_vpvs:.3f}")
        st.metric("Average Poisson's ratio", f"{avg_poisson:.3f}")

        if avg_vpvs < 1.8:
            lith_note = "consistent with a predominantly sandstone-dominated interval"
        elif avg_vpvs < 2.0:
            lith_note = "consistent with a mixed sandstone-shale interval"
        else:
            lith_note = "elevated, consistent with a shale-dominated or carbonate-influenced interval"
        st.write(f"Vp/Vs of {avg_vpvs:.2f} is {lith_note}.")

        if avg_poisson < 0.15:
            geo_note = "low, suggesting a comparatively brittle rock, generally more favorable for hydraulic fracturing."
        elif avg_poisson < 0.30:
            geo_note = "in a moderate range, typical of many conventional reservoir rocks."
        else:
            geo_note = "elevated, suggesting a more ductile rock, generally less favorable for fracture propagation."
        st.write(f"Poisson's ratio of {avg_poisson:.2f} is {geo_note}")

        st.caption(
            "Poisson's ratio and Vp/Vs are computed here from synthetic Vs where real Vs is "
            "unavailable. These are standard geomechanical screening indicators, not a substitute "
            "for a full geomechanical study."
        )

# ================= TAB 3: MODEL VALIDATION =================
with tab3:
    st.markdown(
        "Full validation results behind the final model, using strict leave-one-well-out testing: "
        "each well's prediction uses coefficients fit only from the other 12 wells, never its own data."
    )

    try:
        recalib = pd.read_csv("recalibrated_castagna_results.csv")
        multivar = pd.read_csv("multivariate_results.csv")

        c1, c2, c3 = st.columns(3)
        c1.metric("Fixed Castagna", "27.08 us/ft")
        c2.metric("Recalibrated (final)", f"{recalib['mae'].mean():.2f} us/ft")
        c3.metric("Multivariate (rejected)", f"{multivar['mae'].mean():.2f} us/ft")

        st.markdown("**Per-well comparison**")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(len(recalib))
        width = 0.35
        ax.bar(x - width/2, recalib["mae"], width, label="Recalibrated Castagna (final)", color="#3bc97a")
        ax.bar(x + width/2, multivar.set_index("well").loc[recalib["well"], "mae"].values,
               width, label="Multivariate (rejected)", color="#999999")
        ax.set_xticks(x)
        ax.set_xticklabels(recalib["well"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("MAE (us/ft)")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("**Why more logs did not meaningfully help**")
        st.write(
            "Standardized regression coefficients from the multivariate test showed Vp dominating "
            "by roughly 5 to 8 times over every other log combined. This confirms the shear sonic "
            "relationship is fundamentally a two-variable elastic-property relationship at this "
            "field, not one requiring additional inputs -- a finding reached by testing the added "
            "complexity directly, not assumed in advance."
        )

        st.dataframe(recalib[["well", "mae", "r2"]].rename(
            columns={"well": "Well", "mae": "MAE (us/ft)", "r2": "R-squared"}
        ), use_container_width=True, hide_index=True)

    except FileNotFoundError as e:
        st.warning(f"Validation result file not found: {e}. Run recalibrate_castagna.py and multivariate_baseline.py first.")

# ================= TAB 4: PETROPHYSICS REFERENCE =================
with tab4:
    st.markdown("**Why the shear sonic log matters**")
    st.write(
        "The shear sonic log (DTS), alongside the compressional sonic log (DTC), is a primary "
        "input for geomechanical analysis (wellbore stability, hydraulic fracture design) and for "
        "building synthetic seismograms used to tie well data to seismic surveys. It is more "
        "expensive and time-consuming to acquire than compressional sonic, and is consequently "
        "missing far more often."
    )

    st.markdown("**The Castagna mudrock line**")
    st.write(
        "An empirical linear relationship between compressional and shear velocity, originally "
        "developed for siliciclastic (sandstone and shale) rock: Vs = 0.862 x Vp - 1.172 "
        "(velocities in km/s). Like any empirical correlation, its constants are calibrated to the "
        "rock it was built from, and are not universally applicable without recalibration -- "
        "exactly the finding this project's validation work confirmed directly."
    )

    st.markdown("**Poisson's ratio**")
    st.write(
        "A dimensionless elastic property, computed directly from the Vp/Vs ratio: "
        "nu = ((Vp/Vs)^2 - 2) / (2 x ((Vp/Vs)^2 - 1)). Lower values indicate more brittle rock, "
        "generally more favorable for hydraulic fracture propagation; higher values indicate more "
        "ductile rock. It is a standard, quick geomechanical screening indicator, computed here "
        "directly from the same sonic logs this tool generates."
    )

    st.markdown("**Why this tool does not use a trained classifier or neural network**")
    st.write(
        "The validation results in the Model Validation tab show a simple, two-parameter, "
        "physically grounded relationship already captures the great majority of the achievable "
        "accuracy at this field -- additional model complexity was tested directly and did not "
        "meaningfully improve results. Using a more complex model here would add opacity without "
        "a demonstrated accuracy benefit, which is a poor trade in a workflow whose output feeds "
        "directly into geomechanical and seismic interpretation decisions."
    )

# ================= TAB 5: DATA EXPORT =================
with tab5:
    st.markdown("**Export a well's full log data, including synthetic DTS**")
    selected_well5 = st.selectbox("Select well to export", all_well_names, key="export_well")
    export_data = all_wells[all_wells["WELL"] == selected_well5].sort_values("DEPTH_MD")
    export_data = add_synthetic_dts(export_data)

    export_cols = ["WELL", "DEPTH_MD", "DTC", "DTS", "DTS_synthetic", "GR", "RHOB", "NPHI",
                    "RDEP", "RMED", "CALI"]
    export_cols = [c for c in export_cols if c in export_data.columns]
    export_view = export_data[export_cols]

    st.dataframe(export_view.head(50), use_container_width=True)
    st.caption(f"Showing first 50 of {len(export_view)} rows.")

    csv_bytes = export_view.to_csv(index=False).encode("utf-8")
    st.download_button(f"Download {selected_well5} log data (CSV)", csv_bytes,
                        f"{selected_well5.replace('/', '_')}_logs.csv", "text/csv")