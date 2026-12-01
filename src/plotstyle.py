"""One figure style for the whole report (Week 13 notes, "Figures that speak for themselves").

  * one colour per model in every figure: C in blue (Questions 1 and 2), I in grey, the variants of DP in
    colour-blind-safe accents (Okabe-Ito), always with distinct markers or line styles for grey-scale prints;
  * every figure drawn at the width it is printed at (a share of TEXT_WIDTH_IN), with no text below 8 pt;
  * no top and right spines.
Use it as  `with plt.rc_context(STYLE): fig, ax = plt.subplots(figsize=(0.8 * TEXT_WIDTH_IN, 2.6)) ...`
"""
INK, BLUE, RED, GREY, LIGHT = "#0b0b0b", "#1c5cab", "#b8322f", "#52514e", "#c9c8c4"
COLOR = {"C": BLUE, "I": GREY, "DP^BB": "#e69f00", "soft": RED, "asset": "#009e73", "member": "#cc79a7"}
GRID = "#e1e0dc"
STYLE = {"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8}
TEXT_WIDTH_IN = 16.5 / 2.54          # text width of the report: A4 with 2.25 cm margins


def save(fig, path) -> None:
    """Save a figure as PNG (for viewing) and PDF (for the report), then close it."""
    import matplotlib.pyplot as plt
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=200)
    plt.close(fig)
