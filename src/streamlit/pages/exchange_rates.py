"""Exchange rates page: Norges Bank EUR and USD against NOK.

The series comes from ``src/utils/norges_bank.py``, which reads the committed
EUR/USD slice first, then the local snapshot, then the live EXR service. The page
is the app's evidence that the CA4 currency function works outside the notebook.

The **Latest** window is the one live path: it asks the service only for the
business days after the committed slice (``latest_tail``), so a reviewer can
watch the download happen without the page re-fetching the whole history. The
other windows stay on the pinned slice, byte for byte.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils import norges_bank

LATEST = "Latest"
# The one window that touches the network.

LATEST_BUSINESS_DAYS = 30
# How many business days the Latest chart shows, live tail included.

WINDOWS = {"1 year": 1, "3 years": 3, "5 years": 5, "All": None, LATEST: None}
# Label -> span in years. None means "no year cutoff". Index 2 is the pinned
# 5-year default, so an entry may be appended but the order must not change.


def _latest(
    slice_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, int | None, pd.Timestamp | None]:
    """Append the business days after the slice, reporting the fetch on screen.

    Returns ``(frame, new_days, last_live)``. ``new_days`` is ``None`` when the
    request failed: the caller then shows the slice unchanged rather than a
    half-filled chart. The status panel names the slice's last date, which is the
    date the request starts from — the number is read from the data, never
    hard-coded.
    """
    slice_max = slice_frame["date"].max()
    try:
        with st.status(
            f"Fetching business days after {slice_max:%Y-%m-%d} from Norges Bank…",
            expanded=True,
        ) as status:
            st.write(
                "Requesting only the business days after the committed slice. "
                "Weekends and Norwegian holidays come back empty, which is not "
                "missing data."
            )
            combined, new_days, last_live = norges_bank.load_latest()
            status.update(
                label=f"Checked Norges Bank for business days after {slice_max:%Y-%m-%d}",
                state="complete",
            )
    except Exception as exc:  # network, decode and HTTP failures all land here
        st.error(f"Could not fetch the latest business days: {exc}")
        st.caption("Showing the committed slice; nothing on the chart is live.")
        return slice_frame, None, None
    return combined, new_days, last_live


def main() -> None:
    """Render the rate chart and the latest observations."""
    st.title("Exchange rates")
    st.write(
        "Norges Bank's official exchange rates: NOK per EUR and NOK per USD, "
        "one observation per business day."
    )

    try:
        frame = norges_bank.load()
    except Exception as exc:  # network and decode failures both land here
        st.error(f"Could not load the exchange rates: {exc}")
        st.stop()

    window = st.radio("Window", options=list(WINDOWS), horizontal=True, index=2)

    slice_end = frame["date"].max()
    new_days: int | None = None
    last_live: pd.Timestamp | None = None
    if window == LATEST:
        frame, new_days, last_live = _latest(frame)
        if new_days:
            st.success(f"{new_days} new business days downloaded")
        elif new_days == 0:
            st.info(f"Already current through {slice_end:%Y-%m-%d}")
        if new_days is not None:
            st.caption(
                f"Charting the last {LATEST_BUSINESS_DAYS} business days, "
                "including the live tail. Nothing fetched at run time is committed."
            )

    wide = norges_bank.pivot(frame)
    years = WINDOWS[window]
    if window == LATEST:
        if new_days is not None:
            wide = wide.tail(LATEST_BUSINESS_DAYS)
    elif years is not None:
        cutoff = wide.index.max() - pd.DateOffset(years=years)
        wide = wide.loc[wide.index >= cutoff]

    figure = go.Figure()
    for currency, colour, dash in (
        ("EUR", plot_theme.PRIMARY, "solid"),
        ("USD", plot_theme.ACCENT, "dash"),
    ):
        if currency not in wide:
            continue
        series = wide[currency].dropna()
        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series.to_numpy(),
                mode="lines",
                name=f"NOK per {currency}",
                line={"color": colour, "width": 2, "dash": dash},
            )
        )
    title = "NOK per EUR and USD"
    if window == LATEST and new_days is not None:
        title = f"NOK per EUR and USD — last {LATEST_BUSINESS_DAYS} business days"
    figure.update_layout(
        height=480,
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
        title=title,
        xaxis_title="Date",
        yaxis_title="NOK per unit",
        legend={"orientation": "h"},
        hovermode="x unified",
    )
    st.plotly_chart(figure, width="stretch")

    latest = wide.dropna(how="all").tail(6).round(4)
    latest.index = pd.Index(latest.index.strftime("%Y-%m-%d"), name="Date")
    latest = latest.rename(columns={"EUR": "NOK per EUR", "USD": "NOK per USD"})
    st.subheader("Last six business days")
    st.dataframe(latest, width="stretch")

    st.caption(
        f"{len(wide):,} observations in this window, "
        f"{wide.index.min().date()} to {wide.index.max().date()}. Weekends and "
        "Norwegian holidays are absent rather than interpolated."
    )

    if window == LATEST and last_live is not None:
        st.caption(
            f"The service's latest published business day is {last_live:%Y-%m-%d}; "
            f"the committed slice ends {slice_end:%Y-%m-%d}."
        )


if __name__ == "__main__":
    main()
