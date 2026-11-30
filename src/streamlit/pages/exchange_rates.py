"""Exchange rates page: Norges Bank EUR and USD against NOK.

The series comes from ``src/utils/norges_bank.py``, which reads the committed
EUR/USD slice first, then the local snapshot, then the live EXR service. The page
is the app's evidence that the CA4 currency function works outside the notebook.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils import norges_bank

WINDOWS = {"1 year": 1, "3 years": 3, "5 years": 5, "All": None}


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

    wide = norges_bank.pivot(frame)
    window = st.radio("Window", options=list(WINDOWS), horizontal=True, index=2)
    years = WINDOWS[window]
    if years is not None:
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
    figure.update_layout(
        height=480,
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
        title="NOK per EUR and USD",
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


if __name__ == "__main__":
    main()
