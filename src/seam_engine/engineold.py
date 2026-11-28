from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .bridge import DualNode, TopologyBridge
from .kernels import ConservedSeamCore, FractalSeamKernel


class TopologicalSeamDiscoveryEngine:
    """
    Core Engine integrating:
    1. Dynamic Seam Slicing -> Mints DualNodes (Objects from Arrangements)
    2. Cross-Domain Structural Analogy -> Matches shapes across unrelated domains
    3. Void / Hypothesis Detection -> Flags hollow arrangements missing a core object
    """

    def __init__(self):
        self.kernels: Dict[str, ConservedSeamCore] = {}
        self.active_buffers: Dict[str, List[DualNode]] = {}
        self.object_registry: List[DualNode] = []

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

        if state["unified_cut"] or len(self.active_buffers[domain]) >= 8:
            return self.promote_buffer_to_object(domain)
        return None

    def promote_buffer_to_object(
        self, domain: str, concept_label: Optional[str] = None
    ) -> Optional[DualNode]:
        buf = self.active_buffers.get(domain, [])
        if not buf:
            return None

        macro_obj = DualNode(
            domain=domain,
            label=concept_label or f"EMERGENT_{domain}_{len(self.object_registry) + 1}",
            scale_depth=1,
            sub_nodes=list(buf),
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

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def detect_topological_voids(self, void_threshold: float = 0.55) -> List[Dict[str, Any]]:
        """
        Scans promoted objects using pre-damped simplex trajectories (`pre_E`, `pre_B`, `pre_C`)
        so shock-heavy cyclic arrangements accurately report their hollow interior voids.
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
                            "void_score": round(metrics["void_ratio"], 4),
                            "h2_void_tension": round(metrics["h2_void_tension"], 4),
                            "missing_center_coordinates": {
                                "target_E": round(float(center[0]), 4),
                                "target_B": round(float(center[1]), 4),
                                "target_C": round(float(center[2]), 4),
                            },
                        }
                    )
        return voids


class HierarchicalSeamDiscoveryEngine(TopologicalSeamDiscoveryEngine):
    """
    Discovery Engine enhanced with multi-scale nested DualNode representations
    driven by FractalSeamKernel (depth 0 -> depth 1 shock escalation).
    """

    def __init__(self):
        super().__init__()
        self.kernels: Dict[str, FractalSeamKernel] = {}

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

        state = self.kernels[domain].step(raw_e, raw_b, raw_c)
        micro_node = DualNode(
            domain=domain,
            label=step_label,
            scale_depth=0,
            raw_state=state,
            metadata=metadata or {},
        )
        self.active_buffers[domain].append(micro_node)

        esc = state.get("escalation_state")
        if state["unified_cut"] or (esc and esc.get("unified_cut")):
            target_depth = 1 if (esc and esc.get("unified_cut")) else 0
            return self.promote_hierarchical_buffer(domain, target_depth)

        if len(self.active_buffers[domain]) >= 8:
            return self.promote_hierarchical_buffer(domain, 0)

        return None

    def promote_hierarchical_buffer(
        self, domain: str, max_depth: int, concept_label: Optional[str] = None
    ) -> Optional[DualNode]:
        buf = self.active_buffers.get(domain, [])
        if not buf:
            return None

        macro_obj = DualNode(
            domain=domain,
            label=concept_label
            or f"HIERARCHICAL_{domain}_D{max_depth}_{len(self.object_registry) + 1}",
            scale_depth=max_depth,
            sub_nodes=list(buf),
        )
        macro_obj.zoom_out()
        self.object_registry.append(macro_obj)
        self.active_buffers[domain] = []
        return macro_obj
