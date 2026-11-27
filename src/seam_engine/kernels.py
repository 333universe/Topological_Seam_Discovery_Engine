import math
from typing import Any, Dict, Optional


class ConservedSeamCore:
    """
    Upgraded 64-bit conserved 3+1 Seam Kernel (E + B + C + O = 1.0000).
    Preserves BOTH:
      - Pre-damped simplex coordinates (`pre_E`, `pre_B`, `pre_C`) for true H2 void geometry
      - Post-damped kernel coordinates (`E`, `B`, `C`) for regime slicing & SDI
    """

    def __init__(self, floor: float = 0.20, ceiling: float = 0.40):
        self.floor = floor
        self.ceiling = ceiling
        self.weights = {"E": 0.3333, "B": 0.3333, "C": 0.3333, "O": 0.0001}
        self.in_shock = False

    def step(self, raw_e: float, raw_b: float, raw_c: float) -> Dict[str, Any]:
        total = max(1e-8, raw_e + raw_b + raw_c)
        target = {
            "E": (raw_e / total) * 0.9999,
            "B": (raw_b / total) * 0.9999,
            "C": (raw_c / total) * 0.9999,
        }

        for p in ("E", "B", "C"):
            self.weights[p] = 0.55 * self.weights[p] + 0.45 * target[p]
            self.weights[p] = max(0.05, self.weights[p])

        pool_sum = sum(self.weights[p] for p in ("E", "B", "C"))
        for p in ("E", "B", "C"):
            self.weights[p] *= 0.9999 / pool_sum

        # Snapshot pre-damped simplex coordinates
        pre_e = self.weights["E"]
        pre_b = self.weights["B"]
        pre_c = self.weights["C"]

        damping = 0.0
        mode = "STEADY_STATE"
        if self.weights["C"] > self.ceiling or self.weights["B"] < self.floor:
            damping = 0.65
            mode = "MODE_A_HARD_STABILIZE"
            for p in ("E", "B", "C"):
                self.weights[p] += (0.3333 - self.weights[p]) * damping
            s = sum(self.weights[p] for p in ("E", "B", "C"))
            for p in ("E", "B", "C"):
                self.weights[p] *= 0.9999 / s
        elif self.weights["E"] > (self.ceiling - 0.02) and self.weights["C"] < 0.32:
            mode = "MOMENTUM_GLIDE"

        shear = math.sqrt(sum((pre_val - 0.3333) ** 2 for pre_val in (pre_e, pre_b, pre_c)))
        sdi = (self.weights["C"] / max(1e-6, self.weights["E"])) * (1.0 + 0.75 * damping)

        raw_cut = mode == "MODE_A_HARD_STABILIZE"
        unified_cut = raw_cut and not self.in_shock
        self.in_shock = raw_cut

        return {
            "E": self.weights["E"],
            "B": self.weights["B"],
            "C": self.weights["C"],
            "O": self.weights["O"],
            "pre_E": pre_e,
            "pre_B": pre_b,
            "pre_C": pre_c,
            "mode": mode,
            "seam_shear": shear,
            "sdi": sdi,
            "unified_cut": unified_cut,
        }


class FractalSeamKernel(ConservedSeamCore):
    """
    Scale-aware conserved Seam core capable of escalating shock signatures
    across depth scales (depth 0 micro -> depth 1 macro parent).
    """

    def __init__(self, floor: float = 0.20, ceiling: float = 0.40, depth: int = 0):
        super().__init__(floor, ceiling)
        self.depth = depth
        self.parent_kernel: Optional["FractalSeamKernel"] = None

    def set_parent(self, parent: "FractalSeamKernel") -> None:
        self.parent_kernel = parent

    def step(self, raw_e: float, raw_b: float, raw_c: float) -> Dict[str, Any]:
        state = super().step(raw_e, raw_b, raw_c)
        state["depth"] = self.depth

        if state["unified_cut"] and self.parent_kernel is not None:
            parent_state = self.parent_kernel.step(
                state["E"] * 0.9, state["B"] * 0.9, state["C"] * 0.9
            )
            state["escalation_state"] = parent_state
        else:
            state["escalation_state"] = None

        return state
