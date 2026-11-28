
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .bridge import DualNode, TopologyBridge
from .kernels import ConservedSeamCore, FractalSeamKernel


class TopologicalSeamDiscoveryEngine:
    """
    Core Engine (v0.3) integrating:
    1. Adaptive Topological Slicing -> Mints DualNodes on shock cuts, regime transitions,
       or cyclic loop closures.
    2. Cross-Domain Structural Analogy -> Matches equilibrium-centered shapes across domains.
    3. Void / Hypothesis Detection -> Flags hollow arrangements missing a core object.
    """

    def __init__(
        self,
        min_window: int = 3,
        max_window: int = 32,
        loop_closure_threshold: float = 0.68,
    ):
        self.min_window = min_window
        self.max_window = max_window
        self.loop_closure_threshold = loop_closure_threshold

        self.kernels: Dict[str, ConservedSeamCore] = {}
        self.active_buffers: Dict[str, List[DualNode]] = {}
        self.object_registry: List[DualNode] = []

    def _is_loop_closed(self, buf: List[DualNode]) -> bool:
        """Checks if a trajectory of >= 4 steps has swept a path and returned near its start."""
        if len(buf) < 4:
            return False
        coords = np.array(
            [
                [
                    node.raw_state.get("pre_E", node.raw_state.get("E", 0.3333)),
                    node.raw_state.get("pre_B", node.raw_state.get("B", 0.3333)),
                    node.raw_state.get("pre_C", node.raw_state.get("C", 0.3333)),
                ]
                for node in buf
            ],
            dtype=np.float64,
        )
        step_lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        total_path = float(np.sum(step_lengths))
        if total_path <= 0.15:
            return False
        net_disp = float(np.linalg.norm(coords[-1] - coords))
        closure_ratio = 1.0 - (net_disp / (total_path + 1e-8))
        return closure_ratio >= self.loop_closure_threshold

    def _evaluate_slice_trigger(self, buf: List[DualNode], state: Dict[str, Any]) -> Optional[str]:
        """Determines whether the active buffer has reached a natural topological boundary."""
        if state.get("unified_cut"):
            return "SHOCK_CUT"

        n_steps = len(buf)
        if n_steps >= self.max_window:
            return "MAX_WINDOW_CAP"

        if n_steps < self.min_window:
            return None

        prev_mode = buf[-2].raw_state.get("mode")
        curr_mode = state.get("mode")
        if prev_mode and curr_mode and prev_mode != curr_mode:
            return f"REGIME_SHIFT_{prev_mode}_TO_{curr_mode}"

        if self._is_loop_closed(buf):
            return "LOOP_CLOSURE"

        return None

    def ingest_event(
        self,
        domain: str,
        raw_e: float,
        raw_b: float,
        raw_c: float,
        step_label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[DualNode]:
        if domain not in self.kernels:
            self.kernels[domain] = ConservedSeamCore()
            self.active_buffers[domain] = []

        state = self.kernels[domain].step(raw_e, raw_b, raw_c)
        micro_node = DualNode(
            domain=domain,
            label=step_label,
            scale_depth=0,
            raw_state=state,
            metadata=metadata or {},
        )
        self.active_buffers[domain].append(micro_node)

        slice_reason = self._evaluate_slice_trigger(self.active_buffers[domain], state)
        if slice_reason is not None:
            return self.promote_buffer_to_object(domain, slice_reason=slice_reason)
        return None

    def promote_buffer_to_object(
        self,
        domain: str,
        concept_label: Optional[str] = None,
        slice_reason: str = "MANUAL",
    ) -> Optional[DualNode]:
        buf = self.active_buffers.get(domain, [])
        if not buf:
            return None

        macro_obj = DualNode(
            domain=domain,
            label=concept_label or f"EMERGENT_{domain}_{len(self.object_registry) + 1}",
            scale_depth=1,
            sub_nodes=list(buf),
            metadata={"slice_reason": slice_reason},
        )
        macro_obj.zoom_out()
        self.object_registry.append(macro_obj)
        self.active_buffers[domain] = []
        return macro_obj

    def find_structural_analogies(
        self, query_node: DualNode, top_k: int = 3, cross_domain_only: bool = True
    ) -> List[Tuple[DualNode, float]]:
        q_sig = query_node.zoom_out().signature
        scored: List[Tuple[DualNode, float]] = []

        for candidate in self.object_registry:
            if candidate.node_id == query_node.node_id:
                continue
            if cross_domain_only and candidate.domain == query_node.domain:
                continue
            c_sig = candidate.zoom_out().signature
            similarity = float(np.dot(q_sig, c_sig))
            scored.append((candidate, similarity))

        scored.sort(key=lambda x: x, reverse=True)
        return scored[:top_k]

    def detect_topological_voids(self, void_threshold: float = 0.55) -> List[Dict[str, Any]]:
        """
        Scans promoted objects using pre-damped simplex trajectories (`pre_E`, `pre_B`, `pre_C`)
        and signed winding guards so shock-heavy cyclic arrangements accurately report
        their hollow interior voids.
        """
        voids = []
        for obj in self.object_registry:
            if len(obj.sub_nodes) >= 3:
                geom_traj = TopologyBridge.get_geometric_trajectory(obj)
                mean_shear = float(
                    np.mean([n.raw_state.get("seam_shear", 0.0) for n in obj.sub_nodes])
                )
                metrics = TopologyBridge.compute_void_metrics(geom_traj, mean_shear=mean_shear)

                if metrics["void_ratio"] >= void_threshold:
                    center = metrics["center"]
                    voids.append(
                        {
                            "object_id": obj.node_id,
                            "domain": obj.domain,
                            "label": obj.label,
                            "scale_depth": obj.scale_depth,
                            "slice_reason": obj.metadata.get("slice_reason", "UNKNOWN"),
                            "void_score": round(metrics["void_ratio"], 4),
                            "angular_enclosure": round(metrics.get("angular_enclosure", 1.0), 4),
                            "h2_void_tension": round(metrics["h2_void_tension"], 4),
                            "missing_center_coordinates": {
                                "target_E": round(float(center), 4),
                                "target_B": round(float(center), 4),
                                "target_C": round(float(center), 4),
                            },
                        }
                    )
        return voids


class HierarchicalSeamDiscoveryEngine(TopologicalSeamDiscoveryEngine):
    """
    Discovery Engine (v0.3) maintaining dual-scale buffers:
      - `active_buffers` (`depth=0`): slices immediately on local shock or regime shifts.
      - `macro_buffers` (`depth=1`): bridges across local shock cuts so multi-step
        cyclic orbits complete and promote intact upon `LOOP_CLOSURE` or fractal escalation.
    """

    def __init__(
        self,
        min_window: int = 3,
        max_window: int = 32,
        loop_closure_threshold: float = 0.68,
    ):
        super().__init__(
            min_window=min_window,
            max_window=max_window,
            loop_closure_threshold=loop_closure_threshold,
        )
        self.kernels: Dict[str, FractalSeamKernel] = {}
        self.macro_buffers: Dict[str, List[DualNode]] = {}

    def ingest_event(
        self,
        domain: str,
        raw_e: float,
        raw_b: float,
        raw_c: float,
        step_label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[DualNode]:
        if domain not in self.kernels:
            parent = FractalSeamKernel(depth=1)
            child = FractalSeamKernel(depth=0)
            child.set_parent(parent)
            self.kernels[domain] = child
            self.active_buffers[domain] = []
            self.macro_buffers[domain] = []

        state = self.kernels[domain].step(raw_e, raw_b, raw_c)
        micro_node = DualNode(
            domain=domain,
            label=step_label,
            scale_depth=0,
            raw_state=state,
            metadata=metadata or {},
        )
        self.active_buffers[domain].append(micro_node)
        self.macro_buffers[domain].append(micro_node)

        promoted_obj: Optional[DualNode] = None

        # 1. Local depth=0 slicing on shock cut or regime shift
        slice_reason = self._evaluate_slice_trigger(self.active_buffers[domain], state)
        if slice_reason is not None:
            promoted_obj = self.promote_hierarchical_buffer(
                domain, max_depth=0, slice_reason=slice_reason
            )

        # 2. Macro depth=1 orbit closure or fractal escalation across local shock cuts
        esc = state.get("escalation_state")
        macro_buf = self.macro_buffers[domain]
        if esc and esc.get("unified_cut"):
            promoted_obj = self.promote_macro_buffer(
                domain, slice_reason="FRACTAL_ESCALATION_CUT"
            )
        elif self._is_loop_closed(macro_buf) and len(macro_buf) > len(self.active_buffers[domain]):
            promoted_obj = self.promote_macro_buffer(
                domain, slice_reason="MACRO_LOOP_CLOSURE"
            )
        elif len(macro_buf) >= self.max_window:
            self.macro_buffers[domain] = []

        return promoted_obj

    def promote_hierarchical_buffer(
        self,
        domain: str,
        max_depth: int,
        concept_label: Optional[str] = None,
        slice_reason: str = "MANUAL",
    ) -> Optional[DualNode]:
        buf = self.active_buffers.get(domain, [])
        if not buf:
            return None
        macro_obj = DualNode(
            domain=domain,
            label=concept_label
            or f"HIERARCHICAL_{domain}D{max_depth}{len(self.object_registry) + 1}",
            scale_depth=max_depth,
            sub_nodes=list(buf),
            metadata={"slice_reason": slice_reason},
        )
        macro_obj.zoom_out()
        self.object_registry.append(macro_obj)
        self.active_buffers[domain] = []
        return macro_obj

    def promote_macro_buffer(
        self,
        domain: str,
        concept_label: Optional[str] = None,
        slice_reason: str = "MACRO_ORBIT",
    ) -> Optional[DualNode]:
        buf = self.macro_buffers.get(domain, [])
        if not buf:
            return None
        macro_obj = DualNode(
            domain=domain,
            label=concept_label
            or f"HIERARCHICAL_{domain}D1{len(self.object_registry) + 1}",
            scale_depth=1,
            sub_nodes=list(buf),
            metadata={"slice_reason": slice_reason},
        )
        macro_obj.zoom_out()
        self.object_registry.append(macro_obj)
        self.macro_buffers[domain] = []
        return macro_obj
