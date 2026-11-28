import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class DualNode:
    """
    Represents the Object-Arrangement Duality.
    - As an OBJECT: Defined by its compressed `signature` and `domain`.
    - As an ARRANGEMENT: Defined by its `sub_nodes` (internal relational trajectory).
    """

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    domain: str = "GENERIC"
    label: Optional[str] = None
    scale_depth: int = 0
    sub_nodes: List["DualNode"] = field(default_factory=list)
    raw_state: Dict[str, float] = field(default_factory=dict)
    signature: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_atomic(self) -> bool:
        return len(self.sub_nodes) == 0

    def zoom_in(self) -> List["DualNode"]:
        """Expands the Object into its constituent Arrangement."""
        return self.sub_nodes if self.sub_nodes else [self]

    def zoom_out(self) -> "DualNode":
        """Compresses the Arrangement into a unified Object."""
        if self.signature is None:
            self.signature = TopologyBridge.extract_signature(self)
        return self


class TopologyBridge:
    """
    Translates fluid arrangements into scale-invariant topological signatures (v0.3).
    Features:
      - Pre-damped simplex trajectories (`pre_E`, `pre_B`, `pre_C`)
      - Signed net winding + 2D simplex area gating to reject 1D oscillations
      - Equilibrium-centered 9D signatures for high-contrast cross-domain analogy matching
    """

    _SIMPLEX_U = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    _SIMPLEX_V = np.array([1.0, 1.0, -2.0], dtype=np.float64) / math.sqrt(6.0)

    # Neutral equilibrium baseline for centering 9D signatures across all hypersphere quadrants
    _EQUILIBRIUM_BASELINE = np.array(
        [0.3333, 0.3333, 0.3333, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5],
        dtype=np.float64,
    )

    @staticmethod
    def get_geometric_trajectory(node: DualNode) -> np.ndarray:
        """Extracts pre-damped simplex coordinates (falling back to E/B/C if absent)."""
        return np.array(
            [
                [
                    n.raw_state.get("pre_E", n.raw_state.get("E", 0.3333)),
                    n.raw_state.get("pre_B", n.raw_state.get("B", 0.3333)),
                    n.raw_state.get("pre_C", n.raw_state.get("C", 0.3333)),
                ]
                for n in node.sub_nodes
            ],
            dtype=np.float64,
        )

    @classmethod
    def _compute_signed_enclosure(cls, centered_traj: np.ndarray) -> float:
        """
        Projects 3D simplex offsets onto the 2D simplex plane and computes:
          1. Signed net angular winding (so 1D back-and-forth oscillations cancel out)
          2. Swept 2D polygon area gate (so thin EMA triangles cannot mimic true orbits)
        Returns an enclosure score in [0.0, 1.0].
        """
        if len(centered_traj) < 3:
            return 0.0

        u_coords = centered_traj @ cls._SIMPLEX_U
        v_coords = centered_traj @ cls._SIMPLEX_V
        angles = np.arctan2(v_coords, u_coords)

        # Signed incremental angle deltas wrapped to [-pi, pi]
        deltas = np.diff(angles)
        wrapped_deltas = (deltas + math.pi) % (2.0 * math.pi) - math.pi
        net_winding = abs(float(np.sum(wrapped_deltas)))
        winding_factor = min(1.0, net_winding / math.pi)

        # Swept 2D polygon area via shoelace formula in the simplex plane
        area_2d = 0.5 * abs(
            float(np.sum(u_coords[:-1] * v_coords[1:] - u_coords[1:] * v_coords[:-1]))
        )
        area_gate = min(1.0, area_2d / 0.015)

        return float(winding_factor * area_gate)

    @classmethod
    def compute_void_metrics(cls, traj: np.ndarray, mean_shear: float = 0.0) -> Dict[str, Any]:
        """
        Evaluates whether a trajectory forms an enclosing hollow perimeter around an
        unvisited simplex center (H2 Void).
        """
        if len(traj) < 3:
            return {
                "void_ratio": 0.0,
                "angular_enclosure": 0.0,
                "h2_void_tension": 0.0,
                "center": np.array([0.3333, 0.3333, 0.3333]),
            }

        center = np.mean(traj, axis=0)
        centered = traj - center
        dists = np.linalg.norm(centered, axis=1)
        min_radius = float(np.min(dists))
        max_radius = float(np.max(dists)) + 1e-8

        radial_clearance = float(min_radius / max_radius)
        angular_enclosure = cls._compute_signed_enclosure(centered)
        void_ratio = float(radial_clearance * angular_enclosure)
        h2_void_tension = float(void_ratio * (1.0 + mean_shear))

        return {
            "void_ratio": void_ratio,
            "angular_enclosure": angular_enclosure,
            "h2_void_tension": h2_void_tension,
            "center": center,
        }

    @classmethod
    def extract_signature(cls, node: DualNode) -> np.ndarray:
        """
        Computes a 9-dimensional equilibrium-centered, scale-invariant signature:
        [mean_E, mean_B, mean_C, mean_shear, mean_sdi,
         H0_dispersion, H1_loop_strength, H2_void_tension, bounded_persistence]
        """
        if node.is_atomic():
            s = node.raw_state
            raw_sig = np.array(
                [
                    s.get("E", 0.3333),
                    s.get("B", 0.3333),
                    s.get("C", 0.3333),
                    s.get("seam_shear", 0.0),
                    s.get("sdi", 1.0),
                    0.0,
                    0.0,
                    0.0,
                    0.5,
                ],
                dtype=np.float64,
            )
            centered_sig = raw_sig - cls._EQUILIBRIUM_BASELINE
            norm = np.linalg.norm(centered_sig)
            return centered_sig / norm if norm > 1e-12 else centered_sig

        post_traj = np.array(
            [
                [
                    n.raw_state.get("E", 0.3333),
                    n.raw_state.get("B", 0.3333),
                    n.raw_state.get("C", 0.3333),
                ]
                for n in node.sub_nodes
            ],
            dtype=np.float64,
        )
        geom_traj = cls.get_geometric_trajectory(node)

        shears = np.array([n.raw_state.get("seam_shear", 0.0) for n in node.sub_nodes])
        sdis = np.array([n.raw_state.get("sdi", 1.0) for n in node.sub_nodes])

        mean_ebc = np.mean(post_traj, axis=0)
        mean_shear = float(np.mean(shears))
        mean_sdi = float(np.mean(sdis))

        # H0: Connected dispersion on pre-damped trajectory
        diffs = np.diff(geom_traj, axis=0) if len(geom_traj) > 1 else np.zeros((1, 3))
        step_lengths = np.linalg.norm(diffs, axis=1)
        h0_dispersion = float(np.std(step_lengths)) if len(step_lengths) > 1 else 0.0

        # H1: Cyclic loop / rotational curl on pre-damped trajectory
        if len(geom_traj) >= 3:
            net_displacement = np.linalg.norm(geom_traj[-1] - geom_traj)
            total_path = float(np.sum(step_lengths)) + 1e-8
            loop_closure = 1.0 - (net_displacement / total_path)
            ec_area = 0.5 * abs(
                np.sum(geom_traj[:-1, 0] * geom_traj[1:, 2] - geom_traj[1:, 0] * geom_traj[:-1, 2])
            )
            h1_loop_strength = float(loop_closure * math.sqrt(ec_area + 1e-8))
        else:
            h1_loop_strength = 0.0

        # H2: Pre-damped Void Tension (with signed winding + area guard)
        void_info = cls.compute_void_metrics(geom_traj, mean_shear=mean_shear)
        h2_void_tension = void_info["h2_void_tension"]

        # Bounded Topological Persistence in [0, 1)
        raw_persistence = float(np.mean(step_lengths) / (np.std(step_lengths) + 1e-4))
        bounded_persistence = float(1.0 - math.exp(-raw_persistence))

        raw_sig = np.array(
            [
                mean_ebc,
                mean_ebc,
                mean_ebc,
                mean_shear,
                mean_sdi,
                h0_dispersion,
                h1_loop_strength,
                h2_void_tension,
                bounded_persistence,
            ],
            dtype=np.float64,
        )

        centered_sig = raw_sig - cls._EQUILIBRIUM_BASELINE
        norm = np.linalg.norm(centered_sig)
        return centered_sig / norm if norm > 1e-12 else centered_sig
