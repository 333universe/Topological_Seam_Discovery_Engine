import math
from typing import List, Optional, Tuple
import numpy as np
from .bridge import DualNode, TopologyBridge

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "matplotlib is required for seam_engine.viz. Install it with: pip install matplotlib"
    ) from exc


_SQRT3_OVER_2 = math.sqrt(3.0) / 2.0


def barycentric_to_cartesian(ebc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts (N, 3) simplex coordinates [E, B, C] (where E + B + C ~= 1)
    to 2D equilateral triangle coordinates:
      - Bottom-Left  (0.0, 0.0):       B = 1 (Balance)
      - Bottom-Right (1.0, 0.0):       E = 1 (Efficiency)
      - Top Apex     (0.5, sqrt(3)/2): C = 1 (Change / Criticality)
    """
    pts = np.atleast_2d(np.asarray(ebc, dtype=np.float64))
    sums = np.sum(pts, axis=1, keepdims=True)
    normed = np.where(sums > 1e-12, pts / sums, 1.0 / 3.0)

    e_val = normed[:, 0]
    c_val = normed[:, 2]

    x = e_val + 0.5 * c_val
    y = _SQRT3_OVER_2 * c_val
    return x, y


def draw_simplex_frame(ax: Axes, show_thresholds: bool = True) -> None:
    """Draws the equilateral {E, B, C} simplex boundary, grid lines, and shock thresholds."""
    triangle = Polygon(
        [(0.0, 0.0), (1.0, 0.0), (0.5, _SQRT3_OVER_2)],
        closed=True,
        facecolor="#fafafa",
        edgecolor="#222222",
        linewidth=1.6,
        zorder=1,
    )
    ax.add_patch(triangle)

    # Subtle barycentric grid lines at 0.2, 0.4, 0.6, 0.8
    for level in (0.2, 0.4, 0.6, 0.8):
        # Constant C line
        x_c, y_c = barycentric_to_cartesian(
            np.array([[1.0 - level, 0.0, level], [0.0, 1.0 - level, level]])
        )
        ax.plot(x_c, y_c, color="#e0e0e0", linewidth=0.7, zorder=2)

        # Constant E line
        x_e, y_e = barycentric_to_cartesian(
            np.array([[level, 1.0 - level, 0.0], [level, 0.0, 1.0 - level]])
        )
        ax.plot(x_e, y_e, color="#e0e0e0", linewidth=0.7, zorder=2)

        # Constant B line
        x_b, y_b = barycentric_to_cartesian(
            np.array([[1.0 - level, level, 0.0], [0.0, level, 1.0 - level]])
        )
        ax.plot(x_b, y_b, color="#e0e0e0", linewidth=0.7, zorder=2)

    if show_thresholds:
        # Default ConservedSeamCore shock boundaries: C = 0.40 ceiling, B = 0.20 floor
        x_ceil, y_ceil = barycentric_to_cartesian(np.array([[0.60, 0.0, 0.40], [0.0, 0.60, 0.40]]))
        ax.plot(
            x_ceil,
            y_ceil,
            color="#d9534f",
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
            label="C=0.40 Shock Ceiling",
            zorder=3,
        )

        x_floor, y_floor = barycentric_to_cartesian(np.array([[0.80, 0.20, 0.0], [0.0, 0.20, 0.80]]))
        ax.plot(
            x_floor,
            y_floor,
            color="#f0ad4e",
            linestyle=":",
            linewidth=1.0,
            alpha=0.75,
            label="B=0.20 Shock Floor",
            zorder=3,
        )

    # Neutral Equilibrium Anchor (1/3, 1/3, 1/3)
    eq_x, eq_y = barycentric_to_cartesian(np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]))
    ax.scatter(eq_x, eq_y, marker="+", s=60, color="#777777", zorder=4, label="Equilibrium (1/3)")

    # Vertex Labels
    ax.text(-0.03, -0.04, "B (Balance)", ha="left", va="top", fontsize=9, fontweight="bold")
    ax.text(1.03, -0.04, "E (Efficiency)", ha="right", va="top", fontsize=9, fontweight="bold")
    ax.text(0.50, _SQRT3_OVER_2 + 0.03, "C (Criticality)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, _SQRT3_OVER_2 + 0.10)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_node_simplex(
    node: DualNode,
    ax: Optional[Axes] = None,
    void_threshold: float = 0.45,
    show_thresholds: bool = True,
    show_legend: bool = True,
) -> Axes:
    """
    Plots a promoted DualNode's pre-damped simplex trajectory (`pre_E`, `pre_B`, `pre_C`),
    highlighting shock cuts (`unified_cut`) and any detected hollow H2 void region.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.5), dpi=140)

    draw_simplex_frame(ax, show_thresholds=show_thresholds)

    sub_nodes = node.zoom_in()
    if not sub_nodes:
        return ax

    traj = TopologyBridge.get_geometric_trajectory(node) if not node.is_atomic() else np.array(
        [[
            node.raw_state.get("pre_E", node.raw_state.get("E", 0.3333)),
            node.raw_state.get("pre_B", node.raw_state.get("B", 0.3333)),
            node.raw_state.get("pre_C", node.raw_state.get("C", 0.3333)),
        ]]
    )
    xs, ys = barycentric_to_cartesian(traj)

    # Trajectory path & directional arrows
    ax.plot(xs, ys, color="#1f77b4", linewidth=2.0, alpha=0.85, zorder=5, label="Pre-damped Path")
    for idx in range(len(xs) - 1):
        ax.annotate(
            "",
            xy=(xs[idx + 1], ys[idx + 1]),
            xytext=(xs[idx], ys[idx]),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3, shrinkA=3, shrinkB=3),
            zorder=6,
        )

    # Start & End points
    ax.scatter(xs, ys, color="#2ca02c", s=55, zorder=7, label="Start")
    if len(xs) > 1:
        ax.scatter(xs[-1], ys[-1], color="#1f77b4", edgecolor="white", s=65, zorder=8, label="End")

    # Highlight Shock Cuts (`unified_cut`)
    cut_indices = [i for i, n in enumerate(sub_nodes) if n.raw_state.get("unified_cut")]
    if cut_indices:
        ax.scatter(
            xs[cut_indices],
            ys[cut_indices],
            marker="*",
            s=170,
            color="#d9534f",
            edgecolor="black",
            linewidth=0.6,
            zorder=9,
            label="Shock Cut",
        )

    # Evaluate and shade H2 Void if detected
    mean_shear = float(np.mean([n.raw_state.get("seam_shear", 0.0) for n in sub_nodes]))
    void_info = TopologyBridge.compute_void_metrics(traj, mean_shear=mean_shear)
    void_score = void_info["void_ratio"]

    if void_score >= void_threshold:
        cx, cy = barycentric_to_cartesian(void_info["center"])
        dists_2d = np.hypot(xs - cx, ys - cy)
        inner_r = float(np.min(dists_2d))

        void_disk = Circle(
            (float(cx), float(cy)),
            radius=inner_r,
            facecolor="#9467bd",
            edgecolor="#6a3d9a",
            linestyle="--",
            linewidth=1.3,
            alpha=0.22,
            zorder=4,
            label=f"H2 Void (score={void_score:.2f})",
        )
        ax.add_patch(void_disk)
        ax.scatter(cx, cy, marker="X", s=75, color="#6a3d9a", zorder=8)

    title_str = f"{node.label or node.node_id}\n[{node.domain} | D{node.scale_depth}]"
    if void_score >= void_threshold:
        title_str += f" • Void={void_score:.2f}"
    ax.set_title(title_str, fontsize=10, pad=10)

    if show_legend:
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    return ax


def plot_registry_grid(
    nodes: List[DualNode],
    void_threshold: float = 0.45,
    cols: int = 3,
    save_path: Optional[str] = None,
) -> Figure:
    """
    Renders a multi-panel comparison grid of DualNodes in the {E, B, C} simplex.
    Optionally saves directly to `save_path` (e.g., 'assets/simplex_comparison.png').
    """
    if not nodes:
        raise ValueError("No DualNode objects provided to plot_registry_grid.")

    n_nodes = len(nodes)
    n_cols = min(cols, n_nodes)
    n_rows = math.ceil(n_nodes / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.8 * n_rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, node in enumerate(nodes):
        plot_node_simplex(
            node,
            ax=axes_flat[idx],
            void_threshold=void_threshold,
            show_thresholds=True,
            show_legend=(idx == 0),
        )

    for empty_ax in axes_flat[n_nodes:]:
        empty_ax.axis("off")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
  
