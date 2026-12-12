"""render_mip_pyramid - high-quality image pre-filtering for any zoom level (Pillow).

    1. decode, optionally rotate landscape 90 deg to portrait
    2. Lanczos-resample to fit the cell (aspect kept), centre on a transparent canvas
    3. level n = level n-1 Lanczos-halved:  sizes cell, cell/2, cell/4, cell/8 ...
Drawing an item h px tall from level floor(log2(cell_h / h)) keeps GPU bilinear
filtering within a 2x minification -> no shimmer/aliasing when zoomed out.
Returns [(size, rgba_bytes), ...] (picklable: safe to produce in worker processes).
"""
from gfx_core import Module, register


def build_pyramid(path_or_image, cell, rotate_landscape=True, levels=4):
    from PIL import Image
    if isinstance(path_or_image, Image.Image):
        im = path_or_image.convert("RGBA")
    else:
        with Image.open(path_or_image) as src:
            im = src.convert("RGBA")
    if rotate_landscape and im.width > im.height:
        im = im.transpose(Image.Transpose.ROTATE_90)
    cw, ch = cell
    scale = min(cw / im.width, ch / im.height)
    size = (round(im.width * scale), round(im.height * scale))
    if size != im.size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    if size != tuple(cell):
        canvas = Image.new("RGBA", tuple(cell), (0, 0, 0, 0))
        canvas.paste(im, ((cw - size[0]) // 2, (ch - size[1]) // 2))
        im = canvas
    out = [(im.size, im.tobytes())]
    for lvl in range(1, levels):
        im = im.resize((max(1, cw >> lvl), max(1, ch >> lvl)), Image.Resampling.LANCZOS)
        out.append((im.size, im.tobytes()))
    return out


@register
class MipPyramid(Module):
    NAME = "render_mip_pyramid"
    KIND = "image"

    def __init__(self, cell=(744, 1039), rotate_landscape=True, levels=4, enabled=True):
        super().__init__(enabled=enabled)
        self.cell, self.rotate_landscape, self.levels = tuple(cell), rotate_landscape, levels

    def __call__(self, path_or_image):
        return build_pyramid(path_or_image, self.cell, self.rotate_landscape, self.levels)
