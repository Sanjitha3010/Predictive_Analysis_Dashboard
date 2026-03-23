"""Page 10 — Data Explorer"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import io

def render(df, daily, PL):
    st.subheader("📋 Data Explorer")

    # Column selector
    all_cols = df.columns.tolist()
    selected = st.multiselect("Select columns to display", all_cols, default=all_cols[:10])

    # Filters
    with st.expander("🔍 Column Filters", expanded=False):
        f1, f2 = st.columns(2)
        if "age" in df.columns:
            age_filter = f1.multiselect("Age Group", df["age"].dropna().unique().tolist())
        if "gender" in df.columns:
            gender_filter = f2.multiselect("Gender", df["gender"].dropna().unique().tolist())

    df_view = df.copy()
    try:
        if age_filter:
            df_view = df_view[df_view["age"].isin(age_filter)]
        if gender_filter:
            df_view = df_view[df_view["gender"].isin(gender_filter)]
    except Exception:
        pass

    df_view = df_view[[c for c in selected if c in df_view.columns]]

    # Pagination
    rows_per_page = 50
    total_pages = max(1, (len(df_view) - 1) // rows_per_page + 1)
    page_no = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    start = (page_no - 1) * rows_per_page
    st.dataframe(df_view.iloc[start:start+rows_per_page], use_container_width=True)
    st.caption(f"Showing rows {start+1}–{min(start+rows_per_page, len(df_view))} of {len(df_view)}")

    # Download filtered
    csv = df_view.to_csv(index=False).encode()
    st.download_button("⬇️ Download Filtered Data (CSV)", data=csv,
                       file_name="filtered_data.csv", mime="text/csv")

    st.markdown("---")
    # Statistical summary
    st.markdown("**📊 Statistical Summary (Numerical Features)**")
    num_cols = df_view.select_dtypes(include="number").columns.tolist()
    if num_cols:
        stats = df_view[num_cols].describe(percentiles=[.25,.5,.75]).T
        stats = stats.round(3)
        st.dataframe(stats, use_container_width=True)

    st.markdown("---")
    # Upload for batch prediction
    st.markdown("**⬆️ Batch Prediction — Upload Patient CSV**")
    uploaded = st.file_uploader("Upload CSV with patient records", type=["csv"])
    if uploaded:
        try:
            up_df = pd.read_csv(io.BytesIO(uploaded.read()))
            st.success(f"Loaded {len(up_df)} records.")
            st.dataframe(up_df.head(10), use_container_width=True)

            # Simple synthetic risk scoring on upload
            if "num_medications" in up_df.columns and "time_in_hospital" in up_df.columns:
                up_df["predicted_risk"] = (
                    up_df.get("num_medications", 0) / 40 * 0.3
                    + up_df.get("time_in_hospital", 0) / 14 * 0.2
                    + up_df.get("number_inpatient", 0) / 10 * 0.3
                    + up_df.get("number_emergency", 0) / 10 * 0.2
                ).clip(0.05, 0.95).round(3)
                up_df["risk_label"] = pd.cut(
                    up_df["predicted_risk"], bins=[0,.20,.40,1],
                    labels=["Low","Medium","High"])
                st.markdown("**Batch Prediction Results (preview)**")
                st.dataframe(up_df[["predicted_risk","risk_label"]].head(20),
                             use_container_width=True)
                out = up_df.to_csv(index=False).encode()
                st.download_button("⬇️ Download Predictions", data=out,
                                   file_name="batch_predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error reading file: {e}")

    st.markdown("---")
    # Distribution charts
    st.markdown("**📈 Feature Distributions**")
    chart_col = st.selectbox("Select feature to visualise",
                             num_cols[:15] if len(num_cols)>15 else num_cols)
    if chart_col:
        col_data = df_view[chart_col].dropna()
        fig = go.Figure(go.Histogram(x=col_data, nbinsx=30, marker_color="#58a6ff"))
        fig.add_vline(x=col_data.mean(),  line_dash="dash", line_color="#f85149",
                      annotation_text=f"Mean {col_data.mean():.2f}")
        fig.add_vline(x=col_data.median(), line_dash="dot", line_color="#3fb950",
                      annotation_text=f"Median {col_data.median():.2f}")
        fig.update_layout(**PL, height=280, title_text=f"Distribution of {chart_col}")
        st.plotly_chart(fig, use_container_width=True)
