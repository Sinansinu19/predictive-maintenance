"""Overview page: 3-column fleet monitoring cards, health trends, and activity."""

import pandas as pd
import streamlit as st

from ui.charts import (
    make_arc_progress_gauge,
    make_level_bar_chart,
    make_needle_gauge,
    make_spline_card_chart,
    make_trend_line_chart,
)
from ui.theme import (
    COLORS,
    render_card_header,
    render_card_kpi,
    render_section_heading,
    status_badge,
)


def _compute_fleet_stats(test_data: pd.DataFrame, api_records: list[dict]) -> dict:
    """Compute fleet metrics strictly from live API records or labeled static test data."""
    if api_records:
        df = pd.DataFrame(api_records)
        probs = pd.to_numeric(df.get("probability"), errors="coerce").dropna()
        thresholds = pd.to_numeric(df.get("threshold"), errors="coerce").dropna()
        alerts = df.get("trigger_alert", pd.Series(dtype=bool)).fillna(False).astype(bool)
        anomalies = df.get("anomaly_flag", pd.Series(dtype=bool)).fillna(False).astype(bool)

        # Latest record per machine_id when available
        if "machine_id" in df.columns:
            latest_per_machine = df.groupby("machine_id", sort=False).tail(1)
            total_machines = int(latest_per_machine["machine_id"].nunique())
            m_alerts = latest_per_machine.get("trigger_alert", pd.Series(dtype=bool)).fillna(False).astype(bool)
            m_anomalies = latest_per_machine.get("anomaly_flag", pd.Series(dtype=bool)).fillna(False).astype(bool)
            critical_count = int(m_alerts.sum())
            at_risk_count = int((~m_alerts & m_anomalies).sum())
            healthy_count = max(0, total_machines - critical_count - at_risk_count)
        else:
            total_machines = len(df)
            critical_count = int(alerts.sum())
            at_risk_count = int((~alerts & anomalies).sum())
            healthy_count = max(0, total_machines - critical_count - at_risk_count)

        avg_prob = float(probs.mean()) if not probs.empty else 0.0
        active_thresh = float(thresholds.iloc[-1]) if not thresholds.empty else 0.045
        health_score = (healthy_count / total_machines * 100.0) if total_machines > 0 else 100.0

        return {
            "source": "live_api",
            "source_label": "Live API",
            "source_tone": "online",
            "total_machines": total_machines,
            "healthy_machines": healthy_count,
            "at_risk_machines": at_risk_count,
            "critical_alerts": int(alerts.sum()),
            "avg_failure_prob": avg_prob,
            "overall_health_pct": health_score,
            "active_threshold": active_thresh,
            "prob_series": probs.tolist(),
            "seq_series": df["seq"].tolist() if "seq" in df.columns else list(range(1, len(probs) + 1)),
            "df": df,
        }

    # No live API records available: fall back transparently to static AI4I test dataset metrics
    if not test_data.empty:
        total_records = len(test_data)
        failures = (
            test_data["machine_failure"].fillna(0).astype(int)
            if "machine_failure" in test_data.columns
            else pd.Series([0] * total_records)
        )
        critical_count = int((failures == 1).sum())
        # Elevated tool wear (>180 min) among non-failing records acts as dataset warning indicator
        if "tool_wear_min" in test_data.columns:
            high_wear = (test_data["tool_wear_min"] >= 180) & (failures == 0)
            at_risk_count = int(high_wear.sum())
        else:
            at_risk_count = 0
        healthy_count = max(0, total_records - critical_count - at_risk_count)
        failure_rate = critical_count / total_records if total_records > 0 else 0.0
        health_pct = healthy_count / total_records * 100.0 if total_records > 0 else 0.0

        return {
            "source": "static_dataset",
            "source_label": "AI4I Test Set",
            "source_tone": "info",
            "total_machines": total_records,
            "healthy_machines": healthy_count,
            "at_risk_machines": at_risk_count,
            "critical_alerts": critical_count,
            "avg_failure_prob": failure_rate,
            "overall_health_pct": health_pct,
            "active_threshold": None,
            "prob_series": [],
            "seq_series": [],
            "df": pd.DataFrame(),
        }

    return {
        "source": "empty",
        "source_label": "No Data",
        "source_tone": "neutral",
        "total_machines": 0,
        "healthy_machines": 0,
        "at_risk_machines": 0,
        "critical_alerts": 0,
        "avg_failure_prob": None,
        "overall_health_pct": None,
        "active_threshold": None,
        "prob_series": [],
        "seq_series": [],
        "df": pd.DataFrame(),
    }


def render(test_data: pd.DataFrame, api_records: list[dict], api_online: bool) -> None:
    """Render the redesigned 3-column Overview monitoring dashboard."""
    stats = _compute_fleet_stats(test_data, api_records)
    source = stats["source"]

    if source == "static_dataset":
        banner_msg = (
            "Showing static AI4I 2020 test-set baseline metrics because FastAPI currently has no live "
            "prediction records. Run a prediction on Live Predictions or Machine Analysis to populate live telemetry."
        )
        st.markdown(
            f'<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:10px 14px;'
            f'margin-bottom:14px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">'
            f'<span style="font-size:12.5px;color:#475569;">{banner_msg}</span>'
            f'{status_badge("Static Baseline", "info")}'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif source == "empty":
        st.info("No live API records or test dataset found. Start FastAPI or verify `data/processed/test.csv`.")

    # ========================================================
    # ROW 1: 3-COLUMN MONITORING GRID
    # ========================================================
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True):
            render_card_header("Total Machines", stats["source_label"], stats["source_tone"])
            if source == "live_api" and len(stats["seq_series"]) >= 2:
                fig = make_spline_card_chart(
                    stats["seq_series"],
                    [i + 1 for i in range(len(stats["seq_series"]))],
                    line_color=COLORS["accent"],
                    fill_color=COLORS["accent_soft"],
                    fill=True,
                    height=120,
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            elif source == "static_dataset" and "air_temp_k" in test_data.columns:
                sample = test_data.head(40).reset_index(drop=True)
                fig = make_spline_card_chart(
                    sample.index + 1,
                    sample["air_temp_k"],
                    unit="K",
                    line_color=COLORS["accent"],
                    fill_color=COLORS["accent_soft"],
                    fill=True,
                    height=120,
                    y_range=[float(sample["air_temp_k"].min()) - 1, float(sample["air_temp_k"].max()) + 1],
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            else:
                fig = make_arc_progress_gauge(0, 0, 100, accent_color=COLORS["accent"], height=120)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            sub = "Unique machines in API stream" if source == "live_api" else "Records in AI4I test dataset"
            render_card_kpi(f"{stats['total_machines']:,}", sub)

    with col2:
        with st.container(border=True):
            total = max(stats["total_machines"], 1)
            healthy_pct = (stats["healthy_machines"] / total) * 100.0 if stats["total_machines"] else 0.0
            badge_lbl = "Normal" if healthy_pct >= 80 else ("Warning" if healthy_pct >= 60 else "Critical")
            badge_tone = "normal" if healthy_pct >= 80 else ("warning" if healthy_pct >= 60 else "critical")
            render_card_header("Healthy Machines", badge_lbl, badge_tone)
            fig = make_arc_progress_gauge(
                healthy_pct,
                0,
                100,
                accent_color=COLORS["green"] if healthy_pct >= 80 else COLORS["accent"],
                height=120,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(
                f"{stats['healthy_machines']:,}",
                f"{healthy_pct:.1f}% operating within normal limits",
            )

    with col3:
        with st.container(border=True):
            risk_pct = (stats["at_risk_machines"] / max(stats["total_machines"], 1)) * 100.0
            tone = "normal" if stats["at_risk_machines"] == 0 else ("warning" if risk_pct < 20 else "critical")
            lbl = "Within Range" if stats["at_risk_machines"] == 0 else "Elevated"
            render_card_header("Machines at Risk", lbl, tone)
            fig = make_level_bar_chart(
                risk_pct,
                0,
                100,
                unit="%",
                accent_color=COLORS["amber"] if stats["at_risk_machines"] > 0 else COLORS["accent"],
                height=120,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            sub = (
                "Anomalous without failure alert"
                if source == "live_api"
                else "High tool wear (>=180 min, non-failing)"
            )
            render_card_kpi(f"{stats['at_risk_machines']:,}", sub)

    # ========================================================
    # ROW 2: 3-COLUMN MONITORING GRID
    # ========================================================
    col4, col5, col6 = st.columns(3, gap="medium")

    with col4:
        with st.container(border=True):
            alerts_n = stats["critical_alerts"]
            alert_tone = "normal" if alerts_n == 0 else "critical"
            alert_lbl = "Clear" if alerts_n == 0 else "Critical"
            render_card_header("Critical Alerts", alert_lbl, alert_tone)
            if source == "live_api" and not stats["df"].empty and "trigger_alert" in stats["df"].columns:
                cum_alerts = stats["df"]["trigger_alert"].fillna(False).astype(int).cumsum().tolist()
                fig = make_spline_card_chart(
                    stats["seq_series"],
                    cum_alerts,
                    line_color=COLORS["red"] if alerts_n > 0 else COLORS["green"],
                    fill_color="rgba(220, 38, 38, 0.12)" if alerts_n > 0 else "rgba(22, 163, 74, 0.12)",
                    fill=True,
                    height=120,
                )
            else:
                alert_rate = (alerts_n / max(stats["total_machines"], 1)) * 100.0
                fig = make_needle_gauge(
                    alert_rate,
                    0,
                    max(25.0, alert_rate * 1.5),
                    zones=[(0, 5, "#10B981"), (5, 12, "#F59E0B"), (12, max(25.0, alert_rate * 1.5), "#EF4444")],
                    unit="%",
                    height=120,
                )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            sub = "Live threshold-triggered alerts" if source == "live_api" else "Observed failures in test set"
            render_card_kpi(f"{alerts_n:,}", sub)

    with col5:
        with st.container(border=True):
            avg_p = stats["avg_failure_prob"]
            if avg_p is not None:
                pct_val = avg_p * 100.0
                thresh_pct = (stats["active_threshold"] or 0.045) * 100.0
                p_tone = "critical" if pct_val >= thresh_pct else ("warning" if pct_val >= thresh_pct * 0.6 else "normal")
                p_lbl = "High" if p_tone == "critical" else ("Watch" if p_tone == "warning" else "Normal")
                render_card_header("Average Failure Probability", p_lbl, p_tone)
                if source == "live_api" and len(stats["prob_series"]) >= 2:
                    fig = make_spline_card_chart(
                        stats["seq_series"],
                        [p * 100.0 for p in stats["prob_series"]],
                        unit="%",
                        line_color=COLORS["accent_rose"] if p_tone == "critical" else COLORS["accent"],
                        fill=False,
                        height=120,
                    )
                else:
                    fig = make_needle_gauge(
                        pct_val,
                        0,
                        100,
                        zones=[(0, 10, "#10B981"), (10, 40, "#F59E0B"), (40, 100, "#EF4444")],
                        unit="%",
                        height=120,
                    )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                sub = (
                    f"Mean across {len(stats['prob_series'])} API predictions"
                    if source == "live_api"
                    else "Empirical failure rate in AI4I test set"
                )
                render_card_kpi(f"{pct_val:.2f}%", sub)
            else:
                render_card_header("Average Failure Probability", "No Data", "neutral")
                fig = make_arc_progress_gauge(0, 0, 100, accent_color="#CBD5E1", height=120)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                render_card_kpi("N/A", "Awaiting prediction records")

    with col6:
        with st.container(border=True):
            overall = stats["overall_health_pct"]
            if overall is not None:
                h_tone = "normal" if overall >= 85 else ("warning" if overall >= 65 else "critical")
                h_lbl = "Healthy" if h_tone == "normal" else ("Moderate" if h_tone == "warning" else "At Risk")
                render_card_header("Overall Machine Health", h_lbl, h_tone)
                fig = make_needle_gauge(
                    overall,
                    0,
                    100,
                    zones=[(0, 50, "#EF4444"), (50, 80, "#F59E0B"), (80, 100, "#10B981")],
                    unit="%",
                    height=120,
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                render_card_kpi(f"{overall:.1f}%", "Composite fleet availability index")
            else:
                render_card_header("Overall Machine Health", "No Data", "neutral")
                fig = make_arc_progress_gauge(0, 0, 100, accent_color="#CBD5E1", height=120)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                render_card_kpi("N/A", "No telemetry available")

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    # ========================================================
    # MACHINE HEALTH TREND + RECENT PREDICTION ACTIVITY
    # ========================================================
    trend_col, activity_col = st.columns([1.25, 1], gap="medium")

    with trend_col:
        with st.container(border=True):
            if source == "live_api" and not stats["df"].empty:
                render_card_header("Machine Health Trend", "Live API Stream", "online")
                trend_df = stats["df"].copy()
                trend_df["prob_pct"] = pd.to_numeric(trend_df["probability"], errors="coerce") * 100.0
                trend_df["health_index"] = (100.0 - trend_df["prob_pct"]).clip(0, 100)
                x_col = "seq" if "seq" in trend_df.columns else trend_df.index.name or "reading"
                if x_col not in trend_df.columns:
                    trend_df["reading"] = range(1, len(trend_df) + 1)
                    x_col = "reading"
                fig = make_trend_line_chart(
                    trend_df,
                    x_col=x_col,
                    y_cols=[
                        ("health_index", "Health Index (%)", COLORS["accent"]),
                        ("prob_pct", "Failure Probability (%)", COLORS["accent_rose"]),
                    ],
                    y_title="Percentage (%)",
                    x_title="Prediction Sequence",
                    height=265,
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            elif source == "static_dataset":
                render_card_header("AI4I Sensor Baseline Trend", "Static Dataset", "info")
                sample_df = test_data.head(80).reset_index(drop=True).copy()
                sample_df["Reading"] = sample_df.index + 1
                if "temp_diff_k" not in sample_df.columns and {"process_temp_k", "air_temp_k"}.issubset(sample_df.columns):
                    sample_df["temp_diff_k"] = sample_df["process_temp_k"] - sample_df["air_temp_k"]
                fig = make_trend_line_chart(
                    sample_df,
                    x_col="Reading",
                    y_cols=[
                        ("temp_diff_k", "Temp Differential (K)", COLORS["accent"]),
                    ],
                    y_title="Temp Diff (K)",
                    x_title="Dataset Record Index",
                    height=265,
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                st.caption("Displaying static AI4I 2020 test-set baseline. Live trends appear automatically once predictions are submitted.")
            else:
                render_card_header("Machine Health Trend", "Empty", "neutral")
                st.info("No trend data available yet.")

    with activity_col:
        with st.container(border=True):
            render_card_header(
                "Recent Prediction Activity",
                f"{len(api_records)} Records" if api_records else "No Live Activity",
                "online" if api_records else "neutral",
            )
            if api_records:
                act_df = pd.DataFrame(api_records).tail(8).iloc[::-1].copy()
                cols = [c for c in ["seq", "machine_id", "probability", "trigger_alert", "anomaly_flag"] if c in act_df.columns]
                view = act_df[cols].copy()
                if "probability" in view.columns:
                    view["probability"] = pd.to_numeric(view["probability"], errors="coerce").map(
                        lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "N/A"
                    )
                if "trigger_alert" in view.columns:
                    view["trigger_alert"] = view["trigger_alert"].map(lambda v: "Critical" if v else "Normal")
                if "anomaly_flag" in view.columns:
                    view["anomaly_flag"] = view["anomaly_flag"].map(lambda v: "Anomaly" if v else "Clean")
                view.rename(
                    columns={
                        "seq": "#",
                        "machine_id": "Machine",
                        "probability": "Risk",
                        "trigger_alert": "Status",
                        "anomaly_flag": "Anomaly",
                    },
                    inplace=True,
                )
                st.dataframe(view, use_container_width=True, hide_index=True, height=265)
            else:
                last_session = st.session_state.get("last_result")
                if last_session:
                    fp = last_session.get("failure_prediction", {})
                    st.caption("Latest local session prediction:")
                    st.metric(
                        f"Machine: {last_session.get('machine_id', 'N/A')}",
                        f"{float(fp.get('probability', 0)) * 100:.2f}%",
                        delta="Alert Triggered" if fp.get("trigger_alert") else "Normal Operation",
                    )
                else:
                    render_section_heading("Awaiting Live Predictions")
                    st.caption(
                        "No recent predictions in FastAPI memory. Open Live Predictions or Machine Analysis "
                        "to evaluate a machine reading."
                    )
                    if not api_online:
                        st.warning("FastAPI backend is offline (expected on port 8001).")
