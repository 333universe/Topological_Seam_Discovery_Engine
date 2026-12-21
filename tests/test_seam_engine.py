import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from seam_engine import (
    ConservedSeamCore,
    TelemetryNode,
    TopologyBridge,
    HierarchicalSeamDiscoveryEngine,
    TextTopologicalAdapter,
)

class TestTopologicalSeamEngine(unittest.TestCase):
    def test_3_plus_1_conservation(self):
        """Verify E + B + C + O sums to 1.0 under standard and zero-input conditions."""
        weights = ConservedSeamCore.normalize_3_plus_1(60.0, 20.0, 10.0, seam_shear=10.0)
        total = weights["E"] + weights["B"] + weights["C"] + weights["O"]
        self.assertAlmostEqual(total, 1.0, places=4)

        zero_weights = ConservedSeamCore.normalize_3_plus_1(0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(sum(zero_weights.values()), 1.0, places=4)

    def test_unified_seam_simplex_formula(self):
        """Verify Planck floor enforcement O >= O_P and 1/3 equilibrium symmetry."""
        # Zero shear should still enforce planck_floor = 0.01
        eq_metrics = ConservedSeamCore.compute_unified_seam_metric(33.0, 33.0, 33.0, seam_shear=0.0, planck_floor=0.01)
        self.assertEqual(eq_metrics["O"], 0.01)
        self.assertAlmostEqual(eq_metrics["eq_1_3_target"], 0.33, places=4)
        self.assertAlmostEqual(eq_metrics["boundary_shear_delta"], 0.0, places=4)
        self.assertAlmostEqual(eq_metrics["unified_sigma"], 0.01, places=4)

        # Full 4D tetrahedral symmetry: E = B = C = O = 0.25 -> Delta_(1/3) = 0, Sigma = 0.25
        sym_metrics = ConservedSeamCore.compute_unified_seam_metric(25.0, 25.0, 25.0, seam_shear=25.0, planck_floor=0.01)
        self.assertEqual(sym_metrics["O"], 0.25)
        self.assertEqual(sym_metrics["eq_1_3_target"], 0.25)
        self.assertAlmostEqual(sym_metrics["boundary_shear_delta"], 0.0, places=4)
        self.assertAlmostEqual(sym_metrics["unified_sigma"], 0.25, places=4)

    def test_hollow_void_detection(self):
        """Verify a circular orbit around [50, 50, 50] yields hollowness ~1.0 and triggers a void."""
        engine = HierarchicalSeamDiscoveryEngine()
        for t in range(12):
            angle = (2 * np.pi * t) / 12
            vec = [50.0 + 40.0 * np.cos(angle), 50.0 + 40.0 * np.sin(angle), 50.0, 20.0]
            engine.ingest_vector("Cyclic_Oscillator", vec, domain="SYSTEMS_THEORY")

        engine.promote_all_buffers()
        voids = engine.detect_topological_voids(void_threshold=0.05)

        self.assertEqual(len(voids), 1)
        void = voids[0]
        self.assertEqual(void["label"], "Cyclic_Oscillator")
        self.assertAlmostEqual(void["hollowness"], 1.0, places=3)
        self.assertIn("mean_unified_sigma", void)
        self.assertAlmostEqual(void["center"][0], 50.0, places=2)

    def test_cross_domain_analogy_isomorphism(self):
        """Verify two systems in different domains with matching trajectories achieve ~1.0 similarity."""
        engine = HierarchicalSeamDiscoveryEngine()
        for t in range(8):
            angle = (2 * np.pi * t) / 8
            vec = [40.0 + 25.0 * np.cos(angle), 30.0 + 15.0 * np.sin(angle), 80.0, 10.0]
            engine.ingest_vector("Bio_Process", vec, domain="BIOLOGY")
            engine.ingest_vector("Distributed_Lock", vec, domain="COMPUTER_SCIENCE")

        engine.promote_all_buffers()
        analogies = engine.find_cross_domain_analogies()

        self.assertEqual(len(analogies), 1)
        self.assertAlmostEqual(analogies[0]["Topological Cosine Similarity"], 1.0, places=4)

    def test_text_adapter_and_prompt_generation(self):
        """Verify text chunks map to simplex nodes and generate a valid LLM hypothesis prompt."""
        engine = HierarchicalSeamDiscoveryEngine()
        text_adapter = TextTopologicalAdapter(engine)

        sample_text = (
            "System throughput climbs rapidly during initial load testing. "
            "Memory pressure spikes as garbage collection stalls worker threads. "
            "Backpressure triggers circuit breakers to shed incoming traffic."
        )
        text_adapter.ingest_text(sample_text, label="Service_Mesh_Loop", domain="INFRASTRUCTURE")
        engine.promote_all_buffers()

        voids = engine.detect_topological_voids(void_threshold=0.01)
        self.assertGreaterEqual(len(voids), 1)

        prompt = engine.generate_void_hypothesis_prompt(voids[0])
        self.assertIn("TOPOLOGICAL VOID HYPOTHESIS SYNTHESIS REQUEST", prompt)
        self.assertIn("Unified Seam-Simplex Tension (Sigma)", prompt)

if __name__ == "__main__":
    unittest.main()
