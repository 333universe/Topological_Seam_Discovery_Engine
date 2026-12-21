import numpy as np

class ConservedSeamCore:
    """Enforces 3+1 simplex conservation and unified 1/3 boundary equilibrium metrics."""

    @staticmethod
    def normalize_3_plus_1(e: float, b: float, c: float, seam_shear: float = 0.0) -> dict:
        raw = np.array([max(0.0, float(e)), max(0.0, float(b)), max(0.0, float(c)), max(0.0, float(seam_shear))])
        total = float(np.sum(raw))
        if total <= 1e-9:
            weights = [0.25, 0.25, 0.25, 0.25]
        else:
            weights = (raw / total).tolist()

        return {
            "E": round(weights[0], 4),
            "B": round(weights[1], 4),
            "C": round(weights[2], 4),
            "O": round(weights[3], 4),
        }

    @staticmethod
    def compute_unified_seam_metric(
        e: float,
        b: float,
        c: float,
        seam_shear: float = 0.0,
        planck_floor: float = 0.01,
    ) -> dict:
        """Computes unified Sigma = Delta_(1/3) + O subject to E + B + C + O = 1 and O >= O_P."""
        weights = ConservedSeamCore.normalize_3_plus_1(e, b, c, seam_shear)

        # Enforce minimum quantized Planck void floor O_P
        O = max(weights["O"], float(planck_floor))
        active_sum = weights["E"] + weights["B"] + weights["C"]
        if active_sum <= 1e-9:
            E = B = C = (1.0 - O) / 3.0
        else:
            scale = (1.0 - O) / active_sum
            E, B, C = weights["E"] * scale, weights["B"] * scale, weights["C"] * scale

        # Dynamic 1/3 triangular equilibrium target given void weight O
        eq_1_3 = (1.0 - O) / 3.0
        delta_1_3 = float(np.sqrt((E - eq_1_3) ** 2 + (B - eq_1_3) ** 2 + (C - eq_1_3) ** 2))
        sigma = delta_1_3 + O

        return {
            "E": round(E, 4),
            "B": round(B, 4),
            "C": round(C, 4),
            "O": round(O, 4),
            "eq_1_3_target": round(eq_1_3, 4),
            "boundary_shear_delta": round(delta_1_3, 4),
            "unified_sigma": round(sigma, 4),
        }

class TelemetryNode:
    """Represents a single state observation in raw space and the unified 3+1 simplex."""

    def __init__(self, state_vector, planck_floor: float = 0.01):
        self.raw_state = {
            "target_E": float(state_vector[0]),
            "target_B": float(state_vector[1]),
            "target_C": float(state_vector[2]),
            "seam_shear": float(state_vector[3]) if len(state_vector) > 3 else 0.0,
        }
        self.conserved_weights = ConservedSeamCore.normalize_3_plus_1(
            self.raw_state["target_E"],
            self.raw_state["target_B"],
            self.raw_state["target_C"],
            self.raw_state["seam_shear"],
        )
        self.seam_metrics = ConservedSeamCore.compute_unified_seam_metric(
            self.raw_state["target_E"],
            self.raw_state["target_B"],
            self.raw_state["target_C"],
            self.raw_state["seam_shear"],
            planck_floor=planck_floor,
        )

class TelemetryObject:
    """Dual-view container holding internal relational steps (Arrangement) and summary identity (Object)."""

    def __init__(self, label: str, domain: str, scale_depth: float = 1.0):
        self.label = label
        self.domain = domain
        self.scale_depth = scale_depth
        self.sub_nodes = []
        self.steps = []
