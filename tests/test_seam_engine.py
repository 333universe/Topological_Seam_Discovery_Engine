import math
import numpy as np
import pytest

from seam_engine import (
    ConservedSeamCore,
    DualNode,
    FractalSeamKernel,
    HierarchicalSeamDiscoveryEngine,
    RealTimeIngestionAdapter,
    TextTopologicalAdapter,
    TopologyBridge,
    UnifiedTopologicalSearch,
)


def test_conservation_law():
    """Verify E + B + C + O == 1.0000 across steady, glide, and shock inputs."""
    core = ConservedSeamCore()
    test_inputs = [
        (0.33, 0.33, 0.33),
        (0.90, 0.05, 0.05),
        (0.05, 0.05, 0.90),
        (100.0, 0.01, 50.0),
    ]
    for raw_e, raw_b, raw_c in test_inputs:
        state = core.step(raw_e, raw_b, raw_c)
        total = state["E"] + state["B"] + state["C"] + state["O"]
        assert math.isclose(total, 1.0, rel_tol=1e-9), f"Conservation violated: {total}"
        pre_total = state["pre_E"] + state["pre_B"] + state["pre_C"] + state["O"]
        assert math.isclose(pre_total, 1.0, rel_tol=1e-9)


def test_fractal_kernel_escalation():
    """Verify child shock cut escalates to parent kernel at depth 1."""
    parent = FractalSeamKernel(depth=1)
    child = FractalSeamKernel(depth=0)
    child.set_parent(parent)

    state = child.step(0.05, 0.05, 0.95)
    assert state["mode"] == "MODE_A_HARD_STABILIZE"
    assert state["unified_cut"] is True
    assert state["escalation_state"] is not None
    assert state["escalation_state"]["depth"] == 1


def test_dual_node_zoom_duality():
    """Verify DualNode transitions cleanly between Arrangement (zoom_in) and Object (zoom_out)."""
    children = [
        DualNode(domain="TEST", raw_state={"E": 0.4, "B": 0.3, "C": 0.3, "pre_E": 0.4, "pre_B": 0.3, "pre_C": 0.3}),
        DualNode(domain="TEST", raw_state={"E": 0.3, "B": 0.4, "C": 0.3, "pre_E": 0.3, "pre_B": 0.4, "pre_C": 0.3}),
        DualNode(domain="TEST", raw_state={"E": 0.3, "B": 0.3, "C": 0.4, "pre_E": 0.3, "pre_B": 0.3, "pre_C": 0.4}),
    ]
    macro = DualNode(domain="TEST", label="MacroLoop", sub_nodes=children)
    assert not macro.is_atomic()
    assert len(macro.zoom_in()) == 3

    macro.zoom_out()
    assert macro.signature is not None
    assert macro.signature.shape == (9,)
    assert math.isclose(float(np.linalg.norm(macro.signature)), 1.0, rel_tol=1e-6)


def test_h2_void_detection_preserves_hollow_cycles():
    """Verify pre-damped trajectories orbiting the simplex center are flagged as H2 voids."""
    engine = HierarchicalSeamDiscoveryEngine()
    # Orbit around (1/3, 1/3, 1/3) without visiting the center
    orbit_points = [
        (0.75, 0.15, 0.10),
        (0.15, 0.75, 0.10),
        (0.10, 0.15, 0.75),
        (0.75, 0.15, 0.10),
    ]
    for idx, (e, b, c) in enumerate(orbit_points):
        engine.ingest_event("ORBIT_DOMAIN", e, b, c, step_label=f"pt_{idx}")
    engine.promote_hierarchical_buffer("ORBIT_DOMAIN", max_depth=1, concept_label="Hollow_Orbit")

    voids = engine.detect_topological_voids(void_threshold=0.45)
    assert len(voids) >= 1
    assert any(v["label"] == "Hollow_Orbit" for v in voids)


def test_end_to_end_adapters_and_search():
    """Verify TextTopologicalAdapter, RealTimeIngestionAdapter, and UnifiedTopologicalSearch."""
    engine = HierarchicalSeamDiscoveryEngine()
    text_adapter = TextTopologicalAdapter(engine)
    sensor_adapter = RealTimeIngestionAdapter(engine, domain="SENSORS")
    search = UnifiedTopologicalSearch(engine)

    doc_node = text_adapter.ingest_document(
        "DOCS",
        "Test_Doc",
        "Steady baseline processing continues normally. Suddenly an unexpected anomaly triggers a hard failure!",
    )
    assert doc_node is not None

    for i, vec in enumerate([[1.0, 1.1, 1.0], [1.0, 1.0, 1.1], [15.0, 0.2, 16.0]]):
        sensor_adapter.ingest_vector(vec, step_label=f"tick_{i}")

    registry = search.list_registry()
    assert len(registry) >= 2

    matches = search.search_by_analogy(doc_node.label, top_k=2)
    assert len(matches) >= 1
    assert "topological_similarity" in matches[0]
