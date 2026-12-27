"""Tiện ích trình bày hình: dấu phẩy thập phân, dấu trừ dài. Không tính số liệu nào."""
from matplotlib.ticker import FuncFormatter, ScalarFormatter


def so(x, _=None, n=None):
    """Số kiểu Việt: ``n`` chữ số thập phân, hoặc ngắn nhất (``%g``) nếu ``n`` là ``None``."""
    s = f"{x:.10g}" if n is None else f"{x:.{n}f}"
    return s.replace(".", ",").replace("-", "−")


def dau_phay(fig):
    """Đổi nhãn số của mọi trục tuyến tính trong ``fig`` sang dấu phẩy. Trục log và nhãn đặt tay giữ nguyên."""
    for ax in fig.axes:
        for truc in (ax.xaxis, ax.yaxis):
            if truc.get_scale() == "linear" and type(truc.get_major_formatter()) is ScalarFormatter:
                truc.set_major_formatter(FuncFormatter(so))
    return fig
