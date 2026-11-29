"""Render a browser-side replay of proportional linear static results."""

import json
from pathlib import Path

import numpy as np
from plotly.io import to_html


_PLAYBACK_SCRIPT = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
_PLAYBACK_CONTROLS = """
<style>
body { margin: 0; color: #e3edf6; background: #101e2c; font: 14px system-ui, sans-serif; }
.playback { display: flex; flex-wrap: wrap; align-items: center; gap: .55rem; padding: .55rem .7rem; }
.playback button { color: inherit; background: #223a4e; border: 1px solid #6c889e;
                   border-radius: .3rem; padding: .3rem .65rem; font: inherit; }
.playback button:disabled { opacity: .55; }
.playback label { margin-left: .3rem; white-space: nowrap; }
.playback input { flex: 1 1 90px; min-width: 70px; accent-color: #49cfc7; }
.playback output { min-width: 3ch; text-align: right; }
</style>
<div class="playback" role="group" aria-label="Result playback">
  <button type="button" id="play" disabled>Play</button>
  <button type="button" id="pause" disabled>Pause</button>
  <label for="applied-load">Applied fraction</label>
  <input id="applied-load" type="range" min="0" max="100" step="5" value="100" disabled>
  <output id="load-factor" for="applied-load" aria-live="off">100%</output>
</div>
"""


def playback_html(figure, nodes, offsets, edges, *, autoplay, bounds=None):
    """Send one result and its offsets, with fixed viewport limits for all frames."""
    deformed = nodes + offsets
    lower = np.minimum(nodes.min(axis=0), deformed.min(axis=0))
    upper = np.maximum(nodes.max(axis=0), deformed.max(axis=0))
    if bounds is not None:
        lower = np.minimum(lower, bounds[0])
        upper = np.maximum(upper, bounds[1])
    pad = 0.04 * float(np.max(upper - lower))
    limits = [(float(lo - pad), float(hi + pad)) for lo, hi in zip(lower, upper)]
    figure.update_scenes(xaxis_range=limits[0], yaxis_range=limits[1], zaxis_range=limits[2])
    figure.update_layout(height=475)
    # Only finite numeric solver output and a boolean enter the script. The plot
    # itself uses fixed trace/axis labels and the hashed or fixed mesh identifier.
    config = json.dumps({"nodes": nodes.T.tolist(), "offsets": offsets.T.tolist(),
                         "intensity": figure.data[0].intensity.tolist(), "edges": edges.tolist(),
                         "autoplay": autoplay}, allow_nan=False, separators=(",", ":"))
    script = _PLAYBACK_SCRIPT.replace("__PLAYBACK_CONFIG__", config)
    # Include the installed Plotly bundle so the local workbench works offline.
    return _PLAYBACK_CONTROLS + to_html(figure, full_html=False, auto_play=False, include_plotlyjs=True,
                                       div_id="pyfei-result-plot", config={"displaylogo": False, "responsive": True},
                                       post_script=script)
