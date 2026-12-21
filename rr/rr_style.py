"""Shared style of the manuscript figures (round 6; Paul, 25 Nov 2026): every figure is set in Arial, all text is black,
and labels inside a figure are short, with the explanation left to the figure note.

  rc()            Arial for text and for mathematics; a symbol Arial lacks (the proportional-to and element-of signs)
                  is taken from the sans-serif STIX fallback
  finish(fig)     called just before saving: applies a map of shorter labels, turns every text black, and reports any
                  character in a plain-text label that Arial does not have
"""
import re
import matplotlib
import matplotlib.font_manager as fm
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text

K = "black"


def rc(size=12):
    matplotlib.rcParams.update({
        "font.family": "Arial", "font.size": size, "axes.linewidth": 0.8,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.default": "it", "mathtext.fallback": "stixsans",
        "text.color": K, "axes.labelcolor": K, "axes.titlecolor": K, "xtick.labelcolor": K, "ytick.labelcolor": K,
        "legend.labelcolor": K,
    })


_ARIAL = None


def _arial():
    global _ARIAL
    if _ARIAL is None:
        _ARIAL = FT2Font(fm.findfont(fm.FontProperties(family="Arial"), fallback_to_default=False))
    return _ARIAL


def finish(fig, shorten=None, name=""):
    """shorten: {old label: new label, or None to remove the label}.  Returns the labels left in the figure."""
    shorten = shorten or {}
    used, kept = set(), []
    for t in fig.findobj(Text):
        s = t.get_text()
        if s in shorten:
            used.add(s)
            if shorten[s] is None: t.set_visible(False); t.set_text(""); continue
            t.set_text(shorten[s]); s = shorten[s]
        t.set_color(K)
        if s.strip() and t.get_visible():
            kept.append(s)
            plain = re.sub(r"\$[^$]*\$", "", s)
            miss = sorted({c for c in plain if not c.isspace() and _arial().get_char_index(ord(c)) == 0})
            if miss: print(f"  [{name}] not in Arial: {miss} in {s!r}")
            fam = t.get_fontfamily()
            if fam and fam[0] not in ("Arial", "sans-serif"): print(f"  [{name}] font {fam} in {s!r}")
    for s in shorten:
        if s not in used: print(f"  [{name}] label to shorten not found: {s!r}")
    return kept
