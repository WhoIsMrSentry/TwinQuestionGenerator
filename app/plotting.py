import base64
import io
from typing import Any, Dict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


matplotlib.use("Agg")


def _safe_eval(expression: str, x: np.ndarray) -> np.ndarray:
    allowed = {
        "x": x,
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "pi": np.pi,
        "e": np.e,
    }
    return eval(expression, {"__builtins__": {}}, allowed)


def plot_to_base64(graph: Dict[str, Any]) -> str:
    if not graph or graph.get("type") != "function_plot":
        return ""

    title = graph.get("title") or "Grafik"
    axes = graph.get("axes", {})
    functions = graph.get("functions", [])

    fig = plt.figure(figsize=(7.2, 4.6))
    plotted = False
    for fn in functions:
        expr = fn.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            continue
        domain = fn.get("domain", {})
        x_min = domain.get("min", -10)
        x_max = domain.get("max", 10)
        step = domain.get("step", 0.1)
        x = np.arange(x_min, x_max + step, step)
        try:
            y = _safe_eval(expr, x)
        except Exception:
            continue

        plt.plot(x, y, label=fn.get("label", expr), color=fn.get("color", None))
        plotted = True

    plt.title(title)
    plt.xlabel(axes.get("x_label", "x"))
    plt.ylabel(axes.get("y_label", "y"))
    if axes.get("grid", True):
        plt.grid(True, alpha=0.3)
    if plotted:
        plt.legend()
    plt.tight_layout()

    if not plotted:
        plt.close(fig)
        return ""

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")
