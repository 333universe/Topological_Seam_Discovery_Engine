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
    Translates fluid arrangements into scale-invariant topological signatures.
    Uses pre-damped simplex trajectories (`pre_E`, `pre_B`, `pre_C`) for H0/H1/H2
    homology so shock damping never collapses genuine hollow voids.
    """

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

    @staticmethod
    def compute_void_metrics(traj: np.ndarray, mean_shear: float = 0.0) -> Dict[str, Any]:
        """
        Evaluates whether a trajectory forms a hollow perimeter around an unvisited
        simplex center (H2 Void). Returns raw void_ratio [0..1] and tension-weighted score.
        """
        if len(traj) < 3:
            return {
                "void_ratio": 0.0,
                "h2_void_tension": 0.0,
                "center": np.array([0.3333, 0.3333, 0.3333]),
            }

        center = np.mean(traj, axis=0)
        dists = np.linalg.norm(traj - center, axis=1)
        min_radius = float(np.min(dists))
        max_radius = float(np.max(dists)) + 1e-8

        void_ratio = float(min_radius / max_radius)
        h2_void_tension = float(void_ratio * (1.0 + mean_shear))
        return {
            "void_ratio": void_ratio,
            "h2_void_tension": h2_void_tension,
            "center": center,
        }

    @staticmethod
    def extract_signature(node: DualNode) -> np.ndarray:
        """
        Computes a 9-dimensional scale-invariant signature:
        [mean_E, mean_B, mean_C, mean_shear, mean_sdi,
         H0_dispersion, H1_loop_strength, H2_void_tension, persistence_ratio]
        """
        if node.is_atomic():
            s = node.raw_state
            return np.array(
                [
                    s.get("E", 0.3333),
                    s.get("B", 0.3333),
                    s.get("C", 0.3333),
                    s.get("seam_shear", 0.0),
                    s.get("sdi", 1.0),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
                dtype=np.float64,
            )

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
        geom_traj = TopologyBridge.get_geometric_trajectory(node)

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
            net_displacement = np.linalg.norm(geom_traj[-1] - geom_traj[0])
            total_path = float(np.sum(step_lengths)) + 1e-8
            loop_closure = 1.0 - (net_displacement / total_path)
            ec_area = 0.5 * abs(
                np.sum(geom_traj[:-1, 0] * geom_traj[1:, 2] - geom_traj[1:, 0] * geom_traj[:-1, 2])
            )
            h1_loop_strength = float(loop_closure * math.sqrt(ec_area + 1e-8))
        else:
            h1_loop_strength = 0.0

        # H2: Pre-damped Void Tension
        void_info = TopologyBridge.compute_void_metrics(geom_traj, mean_shear=mean_shear)
        h2_void_tension = void_info["h2_void_tension"]

        # Topological Persistence
        persistence_ratio = float(np.mean(step_lengths) / (np.std(step_lengths) + 1e-4))

        sig = np.array(
            [
                mean_ebc[0],
                mean_ebc[1],
                mean_ebc[2],
                mean_shear,
                mean_sdi,
                h0_dispersion,
                h1_loop_strength,
                h2_void_tension,
                persistence_ratio,
            ],
            dtype=np.float64,
        )

        norm = np.linalg.norm(sig)
        return sig / norm if norm > 1e-12 else sig
