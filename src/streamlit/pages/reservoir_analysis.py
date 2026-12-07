"""Reservoir analysis page: STL decomposition and spectrogram in two tabs.

CRS: none. The filling series is keyed by area, not by coordinate — see
``docs/CA3/crs.md``.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils.analysis import spectrogram_grid, stl_components
from src.utils.magasin import AREA_TYPES, area_numbers_for, filling_series, load_all

# The map stores the three VASS groups by name; the analysis page selects them
# by Magasinstatistikk area number.
WATER_AREA_NUMBERS = {"East": 1, "West": 2, "North": 3}


def render_area_selector() -> tuple[str, int]:
    """Area selector, defaulting to the area picked on the map.

    The map writes ``selected_area`` (for example ``NO3`` or ``East``) into
    session state. Applying it once per change — not on every rerun — keeps the
    selector usable: a manual choice is not overwritten until the map is clicked
    again. Price areas map to ``EL``, the three water groups to ``VASS`` 1–3.
    """
    selection = st.session_state.get("selected_area")
    if selection != st.session_state.get("_applied_area"):
        if isinstance(selection, str) and selection in WATER_AREA_NUMBERS:
            st.session_state["ca3_analysis_area_type"] = "VASS"
            st.session_state["ca3_analysis_area_number_VASS"] = WATER_AREA_NUMBERS[selection]
            st.session_state["_applied_area"] = selection
        elif isinstance(selection, str):
            token = selection.upper().replace(" ", "")
            if token in {"NO", "NO0"}:
                # NO 0 is the national aggregate; it is not EL area 0.
                st.session_state["ca3_analysis_area_type"] = "NO"
                st.session_state["ca3_analysis_area_number_NO"] = 0
                st.session_state["_applied_area"] = selection
            elif token.startswith("NO") and token[2:].isdigit():
                number = int(token[2:])
                if number in area_numbers_for(load_all(), "EL"):
                    st.session_state["ca3_analysis_area_type"] = "EL"
                    st.session_state[f"ca3_analysis_area_number_EL"] = number
                    st.session_state["_applied_area"] = selection
        else:
            st.session_state["_applied_area"] = selection

    if "ca3_analysis_area_type" not in st.session_state and "_saved_area_type" in st.session_state:
        st.session_state["ca3_analysis_area_type"] = st.session_state["_saved_area_type"]

    area_type = st.radio(
        "Area type",
        options=AREA_TYPES,
        horizontal=True,
        key="ca3_analysis_area_type",
        help="EL = price areas, NO = Norway as one area, VASS = reservoir regions.",
    )
    
    number_key = f"ca3_analysis_area_number_{area_type}"
    saved_number_key = f"_saved_area_number_{area_type}"
    
    if number_key not in st.session_state and saved_number_key in st.session_state:
        st.session_state[number_key] = st.session_state[saved_number_key]

    numbers = area_numbers_for(load_all(), area_type)
    area_number = st.selectbox(
        "Area",
        options=numbers,
        format_func=lambda value: f"{area_type} {int(value)}",
        key=number_key,
    )
    
    st.session_state["_saved_area_type"] = area_type
    st.session_state[saved_number_key] = int(area_number)
    
    return area_type, int(area_number)


def render_stl(series) -> None:
    """Render the STL tab: parameters, decomposition and a short summary."""
    st.write(
        "STL splits the weekly filling series into a slowly varying trend, a "
        "repeating annual cycle and the residual."
    )
    left, middle, right = st.columns(3)
    seasonal = left.slider(
        "Seasonal smoother [weeks]",
        min_value=7,
        max_value=51,
        value=13,
        step=2,
        help="Odd window for the seasonal LOESS smoother (default 13).",
    )
    trend = middle.slider(
        "Trend smoother [weeks]",
        min_value=53,
        max_value=301,
        value=101,
        step=2,
        help="Odd window for the trend smoother; must exceed the 52-week period.",
    )
    robust = right.checkbox(
        "Robust fitting",
        value=True,
        help="Down-weights unusual weeks so they do not pull the trend.",
    )

    try:
        components = stl_components(series, seasonal=seasonal, trend=trend, robust=robust)
    except ValueError as error:
        st.error(f"STL could not run with these parameters: {error}")
        return

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        subplot_titles=("Observed", "Trend", "Seasonal", "Residual"),
        vertical_spacing=0.06,
    )
    for row, column in enumerate(("observed", "trend", "seasonal", "resid"), start=1):
        fig.add_trace(
            go.Scatter(x=components.index, y=components[column], mode="lines", name=column),
            row=row, col=1,
        )
    fig.update_layout(
        height=760,
        showlegend=False,
        title="Weekly filling, fraction of capacity",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "All four panels show the same quantity — filling as a fraction of "
        "capacity — but each panel has its own y-scale, so compare shapes rather "
        "than amplitudes. The trend and the annual cycle are fitted components, "
        "not data."
    )

    left, middle, right = st.columns(3)
    left.metric(
        "Trend range",
        f"{components['trend'].min():.2f} – {components['trend'].max():.2f}",
        help="Minimum and maximum of the fitted trend (filling fraction).",
    )
    middle.metric(
        "Seasonal amplitude",
        f"{components['seasonal'].max() - components['seasonal'].min():.2f}",
        help="Peak-to-peak size of the fitted annual cycle.",
    )
    right.metric(
        "Residual std",
        f"{components['resid'].std():.3f}",
        help="Spread left after removing trend and season.",
    )

    with st.expander("What the parameters do"):
        st.write(
            "The **seasonal** smoother controls how quickly the annual pattern "
            "may change between years; the **trend** smoother controls how "
            "smooth the long-term level is. Both must be odd, and the trend "
            "window must be longer than the 52-week period. **Robust** fitting "
            "reduces the influence of exceptional weeks such as drought years."
        )
        st.write(
            "**Why these defaults.** **13 weeks ≈ a quarter-year** for the "
            "seasonal smoother: long enough to smooth the annual shape within a "
            "year, short enough to let it drift between years. **101 weeks ≈ two "
            "years** for the trend: it separates multi-year storage trends from "
            "the annual cycle, and it must stay clear of the 52-week period or "
            "the two components absorb each other (the function raises an error "
            "if it does not). **Robust fitting** is on because single weeks can "
            "move the series violently — early June 1995 rose 12.5 percentage "
            "points in one week, late June 2020 11.0 — and without robust "
            "fitting one such week bends the trend for its whole window."
        )


def render_spectrogram(series) -> None:
    """Render the spectrogram tab: window/overlap controls and the plot."""
    st.write(
        "The spectrogram shows how the strength of each frequency changes over "
        "time. Frequency is measured in cycles per week."
    )
    left, right = st.columns(2)
    window = left.slider(
        "Window length [weeks]",
        min_value=26,
        max_value=260,
        value=52,
        step=26,
        help="One year (52 weeks) is the shortest window that resolves an annual cycle.",
    )
    # The key includes the window so the default overlap resets when the
    # window shrinks and the old value would be invalid.
    overlap = right.slider(
        "Window overlap [weeks]",
        min_value=0,
        max_value=window - 1,
        value=min(window - 1, window // 2),
        step=1,
        key=f"ca3_spectrogram_overlap_{window}",
        help="Samples shared by neighbouring windows; more overlap gives smoother time resolution.",
    )

    try:
        dates, frequencies, power_db = spectrogram_grid(
            series, window=window, overlap=overlap
        )
    except ValueError as error:
        st.error(f"The spectrogram could not be computed: {error}")
        return

    fig = go.Figure(
        go.Heatmap(
            x=dates,
            y=frequencies,
            z=power_db,
            colorscale=list(plot_theme.POWER_SCALE),
            colorbar={"title": "Power [dB]", "thickness": 14},
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.4f} cycles/week<br>%{z:.1f} dB<extra></extra>",
        )
    )
    fig.update_layout(
        height=520,
        title="Power by frequency and time",
        xaxis_title="Date",
        yaxis_title="Frequency [cycles/week]",
    )
    st.plotly_chart(fig, width="stretch")

    left, middle, right = st.columns(3)
    left.metric("Segments", f"{len(dates):,}")
    middle.metric(
        "Frequency step [cycles/week]",
        f"{frequencies[1] - frequencies[0]:.4f}",
        help="Distance between adjacent rows of the heat map.",
    )
    right.metric(
        "Annual band [cycles/week]",
        "0.0192",
        help="1/52: where the yearly draw-down and refill appears.",
    )

    with st.expander("How to read the spectrogram"):
        st.write(
            "Bright colours mean strong variation at that frequency and time. "
            "The persistent band near **0.019 cycles/week** is the annual "
            "cycle; weaker bands above it are harmonics because the reservoir "
            "fills faster than it is drawn down. A longer window sharpens the "
            "frequency axis; a shorter window sharpens the time axis."
        )
        st.write(
            "**Why these defaults.** **52 weeks = one year** is the shortest "
            "window that resolves the annual cycle: the frequency resolution is "
            "1/52 ≈ 0.0192 cycles/week, exactly the band you are looking for, "
            "and a shorter window blurs that band into the trend. **26 weeks of "
            "overlap = 50 %**: frequency resolution depends only on the window, "
            "so the overlap buys a smoother time axis at the cost of compute. "
            "The axis stops at **0.1 cycles/week** — one cycle per ten weeks — "
            "because faster variation in a weekly reservoir series is noise that "
            "would flatten the bands that matter."
        )


def main() -> None:
    """Render the page."""
    st.title("Reservoir analysis")
    st.write(
        "STL decomposition and spectrogram of the weekly reservoir filling "
        "series from NVE Magasinstatistikk."
    )

    area_type, area_number = render_area_selector()
    try:
        series = filling_series(area_type, area_number)
    except Exception as error:  # API/cache errors should be shown, not traced.
        st.error(f"Could not load the filling series: {error}")
        st.stop()

    st.caption(
        f"{area_type} {area_number}: {len(series):,} weekly observations. "
        "Filling is NVE's filling fraction (fyllingsgrad), 0–1 of capacity."
    )

    # st.tabs keeps both analyses on one page, as required by the task.
    stl_tab, spectrogram_tab = st.tabs(["STL", "Spectrogram"])
    with stl_tab:
        render_stl(series)
    with spectrogram_tab:
        render_spectrogram(series)


if __name__ == "__main__":
    main()
