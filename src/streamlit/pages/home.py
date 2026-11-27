"""Home page: what this app is, and where the four CA4 groups start."""

from __future__ import annotations

import streamlit as st


def main() -> None:
    """Render the front page and the current selection."""
    st.title("IND320 — reservoirs, weather and money")
    st.write(
        "Four rounds of project work in one app: Magasinstatistikk reservoir "
        "data, ERA5 weather, ENTSO-E cross-border flows and Norges Bank "
        "exchange rates. Part 4 adds the forecast and the map."
    )

    selected = st.session_state.get("selected_area")
    if selected:
        st.info(f"Current area selection: **{selected}** (from the map).")
    else:
        st.caption("No area selected yet — pick one on the map.")

    st.subheader("Where to start")
    left, right = st.columns(2)
    with left:
        st.markdown(
            "**Reservoir** — the merged overview (chart and table), the CA3 "
            "analysis (STL, spectrogram, SPC, LOF) and the new weekly forecast."
        )
        st.markdown(
            "**Weather** — data quality, the GeoJSON map and the "
            "weather-versus-filling correlation."
        )
    with right:
        st.markdown(
            "**Market** — cross-border flows from MongoDB and the EUR/USD "
            "series from Norges Bank."
        )
        st.markdown(
            "Every analysis page reads the same area selection; changing it on "
            "the map moves the analysis and the forecast with it."
        )

    st.divider()
    st.caption(
        "Data: NVE Magasinstatistikk · ERA5 via open-meteo · ENTSO-E · Norges "
        "Bank EXR. Code and notebooks: github.com/Kunii/IND320-hush."
    )


if __name__ == "__main__":
    main()
