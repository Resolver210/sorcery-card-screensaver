"""layout_scrolling_grid - an endless grid of equal cells scrolled per column.

Geometry for a target of size (W, H) and a base cell (cell_w, cell_h):
    zoom'  = min(zoom, 0.96 H / cell_h)              if fit_full (a whole cell always fits)
    cw, ch = cell * zoom',   gap = gap * zoom'
    cols   = max(1, (W - gap) // (cw + gap))
    row_h  = ch + gap
    x0     = (W - (cols * cw + (cols - 1) * gap)) / 2        columns centred
    y0     = gap,  or (H - (rows_fit * row_h - gap)) / 2      if center_rows
    item(r, c).y_top = y0 + (r - p_c) * row_h                 p_c = scroll position of column c (rows)

items() yields unwarped Items (row/col set, data=(r, c)) covering the virtual y-range
[v0, v1] (default the screen, widened by any effect chain's expand_range()).
It also writes grid_w, x_left, row_h, cols into frame.extra for effects that need them
(e.g. fx_polar_tunnel).
"""
import math

from gfx_core import Item, Module, Param, register


@register
class ScrollingGrid(Module):
    NAME = "layout_scrolling_grid"
    KIND = "layout"
    PARAMS = {
        "cell_w": Param(744.0, 1, None, 1, "base cell width (px)"),
        "cell_h": Param(1039.0, 1, None, 1, "base cell height (px)"),
        "zoom": Param(1.0, 0.05, 4, 0.01, "cell scale"),
        "gap": Param(16.0, 0, 400, 1, "gap between cells at zoom 1 (px)"),
        "fit_full": Param(False, doc="shrink zoom so a whole cell fits vertically"),
        "center_rows": Param(False, doc="centre the rows that fit fully on screen"),
        "max_rows_per_col": Param(120.0, 1, 1000, 1, "safety cap per column"),
    }

    def geometry(self, frame):
        W, H = frame.width, frame.height
        zoom = self.zoom
        if self.fit_full:
            zoom = min(zoom, 0.96 * H / self.cell_h)
        cw, ch = max(1, round(self.cell_w * zoom)), max(1, round(self.cell_h * zoom))
        gap = round(self.gap * zoom)
        cols = max(1, (W - gap) // (cw + gap))
        row_h = ch + gap
        x0 = (W - (cols * cw + (cols - 1) * gap)) // 2
        y0 = gap
        if self.center_rows:
            rows_fit = max(1, (H + gap) // row_h)
            y0 = (H - (rows_fit * row_h - gap)) / 2
        g = dict(cw=cw, ch=ch, gap=gap, cols=cols, row_h=row_h, x0=x0, y0=y0, zoom=zoom,
                 grid_w=cols * (cw + gap), x_left=x0 - gap / 2)
        frame.extra.update(grid_w=g["grid_w"], x_left=g["x_left"], row_h=row_h, cols=cols)
        return g

    def items(self, frame, col_positions, col_activity=None, effects=None, v0=None, v1=None):
        g = self.geometry(frame)
        cw, ch, row_h, y0 = g["cw"], g["ch"], g["row_h"], g["y0"]
        v0 = 0.0 if v0 is None else v0
        v1 = float(frame.height) if v1 is None else v1
        if effects is not None:
            v0, v1 = effects.expand_range(v0, v1, frame)
        for c, pc in enumerate(col_positions[:g["cols"]]):
            act = 1.0 if col_activity is None else col_activity[c]
            r_start = math.floor(pc + (v0 - y0 - ch) / row_h)
            r_end = min(math.floor(pc + (v1 - y0) / row_h), r_start + int(self.max_rows_per_col))
            x = g["x0"] + c * (cw + g["gap"]) + cw / 2
            for r in range(r_start, r_end + 1):
                yt = y0 + (r - pc) * row_h
                yield Item(x=x, y=yt + ch / 2, w=cw, h=ch, activity=act, row=r, col=c, data=(r, c))
