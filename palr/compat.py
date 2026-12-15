"""Runtime fixes so GART (2023) runs on current Colab (Pillow >= 11, Matplotlib >= 3.10).

Import this BEFORE importing anything from GART. It changes no maths:
  * imageio writers: float images in [0,1] are converted to uint8 (new Pillow refuses float32 RGB).
  * matplotlib: re-adds FigureCanvasAgg.tostring_rgb (removed in 3.10, used by GART's viz).
"""
import numpy as np


def _to_uint8(im):
    a = np.asarray(im)
    if a.dtype.kind == "f":
        if a.size and np.nanmax(a) > 1.5:  # already 0..255 floats
            a = a / 255.0
        a = (np.clip(np.nan_to_num(a), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    elif a.dtype == bool:
        a = a.astype(np.uint8) * 255
    return a


def _wrap_single(fn):
    def w(uri, im, *a, **k):
        return fn(uri, _to_uint8(im), *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_multi(fn):
    def w(uri, ims, *a, **k):
        return fn(uri, [_to_uint8(i) for i in ims], *a, **k)
    w.__wrapped__ = fn
    return w


def apply():
    import imageio
    mods = [imageio]
    try:
        import imageio.v2 as v2
        mods.append(v2)
    except Exception:
        pass
    for m in mods:
        for name in ("imsave", "imwrite"):
            f = getattr(m, name, None)
            if f is not None and not hasattr(f, "__wrapped__"):
                setattr(m, name, _wrap_single(f))
        for name in ("mimsave", "mimwrite"):
            f = getattr(m, name, None)
            if f is not None and not hasattr(f, "__wrapped__"):
                setattr(m, name, _wrap_multi(f))
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        if not hasattr(FigureCanvasAgg, "tostring_rgb"):
            FigureCanvasAgg.tostring_rgb = lambda self: np.asarray(self.buffer_rgba())[..., :3].tobytes()
    except Exception:
        pass


apply()
