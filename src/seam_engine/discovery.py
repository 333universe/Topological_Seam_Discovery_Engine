import numpy as np
from .core import TelemetryNode, TelemetryObject
from .topology import TopologyBridge

class HierarchicalSeamDiscoveryEngine:
    """Orchestrates multi-domain object promotion, H2 void scanning, analogy search, and LLM prompt generation."""

    def __init__(self):
        self.object_registry = []
        self.buffer = {}

    def register_object(self, label: str, domain: str, scale_depth: float = 1.0) -> TelemetryObject:
        for existing in self.object_registry:
            if existing.label == label:
                return existing
        obj = TelemetryObject(label, domain, scale_depth)
        self.object_registry.append(obj)
        self.buffer[label] = []
        return obj

    def ingest_vector(self, label: str, state_vector: list, domain: str = "GENERAL", scale_depth: float = 1.0):
        if label not in self.buffer:
            self.register_object(label, domain, scale_depth)
        self.buffer[label].append(state_vector)

    def promote_all_buffers(self):
        for obj in self.object_registry:
            for vec in self.buffer.get(obj.label, []):
                obj.sub_nodes.append(TelemetryNode(vec))
                obj.steps.append(f"Promoted {vec}")
            self.buffer[obj.label] = []

    def detect_topological_voids(self, void_threshold: float = 0.05) -> list:
        voids = []
        for obj in self.object_registry:
            if len(obj.sub_nodes) >= 3:
                geom_traj = TopologyBridge.get_geometric_trajectory(obj)
                mean_shear = float(np.mean([n.raw_state.get("seam_shear", 0.0) for n in obj.sub_nodes]))
                mean_sigma = float(np.mean([n.seam_metrics["unified_sigma"] for n in obj.sub_nodes]))
                mean_eq_target = float(np.mean([n.seam_metrics["eq_1_3_target"] for n in obj.sub_nodes]))
                metrics = TopologyBridge.compute_void_metrics(geom_traj, mean_shear=mean_shear)

                if metrics["void_ratio"] >= void_threshold:
                    voids.append({
                        "label": obj.label,
                        "domain": obj.domain,
                        "void_score": round(metrics["void_ratio"], 4),
                        "hollowness": round(metrics["hollowness"], 4),
                        "h2_void_tension": round(metrics["h2_void_tension"], 4),
                        "mean_unified_sigma": round(mean_sigma, 4),
                        "eq_1_3_target": round(mean_eq_target, 4),
                        "center": [round(x, 4) for x in metrics["center"]],
                        "uncompensated_shear": round(mean_shear, 4),
                    })
        return voids

    def find_cross_domain_analogies(self) -> list:
        analogies = []
        sigs = {obj.label: (obj.domain, TopologyBridge.get_9d_signature(obj)) for obj in self.object_registry}
        labels = list(sigs.keys())

        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                l1, l2 = labels[i], labels[j]
                d1, s1 = sigs[l1]
                d2, s2 = sigs[l2]
                norm = np.linalg.norm(s1) * np.linalg.norm(s2)
                sim = float(np.dot(s1, s2) / (norm + 1e-9))
                analogies.append({
                    "Object A": f"{l1} ({d1})",
                    "Object B": f"{l2} ({d2})",
                    "Topological Cosine Similarity": round(sim, 4),
                })
        return sorted(analogies, key=lambda x: x["Topological Cosine Similarity"], reverse=True)

    @staticmethod
    def generate_void_hypothesis_prompt(void_record: dict) -> str:
        c = void_record["center"]
        sigma = void_record.get("mean_unified_sigma", "N/A")
        eq_target = void_record.get("eq_1_3_target", "N/A")
        return (
            f"TOPOLOGICAL VOID HYPOTHESIS SYNTHESIS REQUEST:\n"
            f"- Target System: {void_record['label']} [Domain: {void_record['domain']}]\n"
            f"- H2 Void Tension: {void_record['h2_void_tension']} | Hollowness Factor: {void_record['hollowness']}\n"
            f"- Unified Seam-Simplex Tension (Sigma): {sigma} | 1/3 Equilibrium Weight: {eq_target}\n"
            f"- Uncompensated Seam Shear: {void_record['uncompensated_shear']}\n"
            f"- Unvisited Attractor Coordinates: E={c[0]}, B={c[1]}, C={c[2]}\n"
            f"TASK: The system oscillates around a hollow equilibrium center without ever stabilizing there. "
            f"Propose a stabilizing mechanism or missing state variable at [E={c[0]}, B={c[1]}, C={c[2]}] "
            f"that resolves the {void_record['uncompensated_shear']} seam shear and restores 1/3 simplex balance."
        )
