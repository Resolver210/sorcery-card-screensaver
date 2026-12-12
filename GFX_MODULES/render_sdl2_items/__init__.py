"""render_sdl2_items - draw Items with pygame._sdl2 textures (GPU), honouring every Item field.

    rect   = centre/size -> integer rect
    alpha  -> Texture.alpha, tint -> Texture.color, angle/mirror -> Texture.draw(angle, flip_x)
Items without a texture get a placeholder rectangle blended toward the background by alpha.
Also: mip_level(h, full_h, levels) picks the pre-filtered level whose height >= h
(see render_mip_pyramid).
"""
import math

from gfx_core import Module, register


def mip_level(drawn_h, full_h, levels):
    """Smallest pre-filtered level still at least as tall as the drawn item."""
    if drawn_h <= 0:
        return levels - 1
    return min(levels - 1, max(0, int(math.log2(full_h / drawn_h))))


@register
class SDL2ItemRenderer(Module):
    NAME = "render_sdl2_items"
    KIND = "render"

    def __init__(self, renderer=None, background=(12, 12, 16, 255), placeholder=(28, 28, 36, 255),
                 enabled=True):
        super().__init__(enabled=enabled)
        self.renderer, self.background, self.placeholder = renderer, background, placeholder

    def draw(self, items, texture_for):
        """texture_for(item) -> pygame._sdl2.video.Texture or None."""
        import pygame
        r = self.renderer
        for it in items:
            rect = pygame.Rect(*it.rect())
            tex = texture_for(it)
            if tex is not None:
                tex.alpha = round(255 * max(0.0, min(1.0, it.alpha)))
                tex.color = it.tint255()
                if it.angle or it.mirror:
                    tex.draw(dstrect=rect, angle=it.angle, flip_x=it.mirror)
                else:
                    tex.draw(dstrect=rect)
            else:
                a = max(0.0, min(1.0, it.alpha))
                r.draw_color = tuple(round(b + (p - b) * a) for b, p in zip(self.background, self.placeholder))
                r.fill_rect(rect)
