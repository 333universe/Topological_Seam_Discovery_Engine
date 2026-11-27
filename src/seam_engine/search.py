from typing import Any, Dict, List, Optional
from .engine import HierarchicalSeamDiscoveryEngine


def generate_void_hypothesis_prompt(void_data: Dict[str, Any], domain_context: str = "") -> str:
    """
    Translates a detected topological void's unvisited E-B-C coordinates into
    a structured analytical prompt for LLM hypothesis synthesis.
    """
    coords = void_data.get("missing_center_coordinates", {})
    target_e = coords.get("target_E", 0.0)
    target_b = coords.get("target_B", 0.0)
    target_c = coords.get("target_C", 0.0)

    return f"""SYSTEM:
You are an expert systems theorist and symbolic hypothesis generator. Examine the structural 'topological void' detected in a dynamic arrangement and hypothesize what missing concept, stabilizing factor, or interaction loop occupies this void.

SIMPLEX DEFINITIONS:
- E (Efficiency / Momentum): Continuity, causal inertia, and steady throughput.
- B (Balance / Coherence): Homeostasis, structural regularity, and baseline anchoring.
- C (Change / Criticality): Novelty entropy, branching complexity, and phase transition stress.

DOMAIN: {void_data.get('domain', 'GENERIC')}
EMERGENT OBJECT LABEL: {void_data.get('label', 'UNKNOWN')}
VOID RATIO: {void_data.get('void_score', 'N/A')} | H2 VOID TENSION: {void_data.get('h2_void_tension', 'N/A')}

UNVISITED BALANCE ANCHOR (MISSING CENTER):
- Target E: {target_e}
- Target B: {target_b}
- Target C: {target_c}

DOMAIN CONTEXT:
{domain_context or 'No specific domain clue provided; infer from simplex balance.'}

TASK:
1. **Topological Diagnosis**: Interpret what the E-B-C coordinates reveal about the system's missing middle ground.
2. **Missing Element Hypothesis**: Propose a concrete phenomenon, protocol, or entity matching those coordinates.
3. **Stabilization Impact**: Predict how introducing this missing element closes the H2 void and damps extreme oscillations."""


class UnifiedTopologicalSearch:
    """
    Unified search router over HierarchicalSeamDiscoveryEngine:
      1. `search_by_analogy`: Cross-domain structural isomorphism search
      2. `search_for_discoveries`: Negative-space / H2 void search + hypothesis prompts
      3. `zoom_inspect`: Object -> Arrangement scale inspection
      4. `list_registry`: View all promoted DualNode objects
    """

    def __init__(self, engine: HierarchicalSeamDiscoveryEngine):
        self.engine = engine

    def list_registry(self) -> List[Dict[str, Any]]:
        return [
            {
                "node_id": o.node_id,
                "label": o.label,
                "domain": o.domain,
                "scale_depth": o.scale_depth,
                "enclosed_steps": len(o.sub_nodes),
            }
            for o in self.engine.object_registry
        ]

    def search_by_analogy(self, query_label: str, top_k: int = 3) -> List[Dict[str, Any]]:
        target = next((o for o in self.engine.object_registry if o.label == query_label), None)
        if not target:
            return [{"error": f"Object '{query_label}' not found in registry."}]

        matches = self.engine.find_structural_analogies(
            target, top_k=top_k, cross_domain_only=True
        )
        return [
            {
                "matched_label": m.label,
                "matched_domain": m.domain,
                "scale_depth": m.scale_depth,
                "topological_similarity": round(score, 4),
                "enclosed_steps": len(m.sub_nodes),
            }
            for m, score in matches
        ]

    def search_for_discoveries(
        self, void_threshold: float = 0.55, domain_hints: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        voids = self.engine.detect_topological_voids(void_threshold=void_threshold)
        discoveries = []
        for v in voids:
            hint = (domain_hints or {}).get(v["domain"], "")
            v["hypothesis_prompt"] = generate_void_hypothesis_prompt(v, domain_context=hint)
            discoveries.append(v)
        return discoveries

    def zoom_inspect(self, object_label: str) -> List[Dict[str, Any]]:
        target = next((o for o in self.engine.object_registry if o.label == object_label), None)
        if not target:
            return []
        return [
            {
                "step": n.label,
                "mode": n.raw_state.get("mode"),
                "shear": round(n.raw_state.get("seam_shear", 0.0), 4),
                "pre_EBC": [
                    round(n.raw_state.get("pre_E", 0.0), 3),
                    round(n.raw_state.get("pre_B", 0.0), 3),
                    round(n.raw_state.get("pre_C", 0.0), 3),
                ],
            }
            for n in target.zoom_in()
        ]
