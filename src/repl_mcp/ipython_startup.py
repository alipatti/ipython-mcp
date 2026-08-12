from IPython.core.getipython import get_ipython
import IPython.core.page

ip = get_ipython()

if not ip:
    raise RuntimeError("no running ipython")


def _page(data: str, **kwargs) -> None:
    print(data)


# disable pager
IPython.core.page.page = _page

# disable colors
ip.run_line_magic("colors", "NoColor")

# autoreload
ip.run_line_magic("load_ext", "autoreload")
ip.run_line_magic("autoreload", "2")

# configure matplotlib
try:
    import matplotlib
    import matplotlib_inline.backend_inline as bi

    ip.run_line_magic("matplotlib", "inline")
    matplotlib.use("Agg")
    bi.set_matplotlib_formats("png")
    matplotlib.rcParams["figure.dpi"] = 72

except ImportError:
    pass

# remove evidence
ip.run_line_magic("reset", "-f")
