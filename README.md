# Topological Seam Discovery Engine

A lightweight Python and NumPy engine for mapping telemetry and text streams onto a conserved 3+1 simplex, detecting hollow \(H_2\) topological voids, matching cross-domain structural analogies, and generating LLM hypothesis prompts.

## Core Architecture

- **`ConservedSeamCore` (`src/seam_engine/core.py`)**: Enforces 3+1 simplex conservation across Efficiency (\(E\)), Balance (\(B\)), Change (\(C\)), and Observer (\(O\)) weights (\(E + B + C + O = 1.0\)).
- **`TopologyBridge` (`src/seam_engine/topology.py`)**: Computes 9D scale-invariant topological signatures, true hollowness metrics, and \(H_2\) void tension.
- **`RealTimeIngestionAdapter` & `TextTopologicalAdapter` (`src/seam_engine/adapters.py`)**: Ingests 4D numeric telemetry vectors (`[E, B, C, seam_shear]`) and segments prose or code via deterministic `blake2b` hashing.
- **`HierarchicalSeamDiscoveryEngine` (`src/seam_engine/discovery.py`)**: Manages object promotion, \(H_2\) void detection, cosine-similarity analogy search, and LLM hypothesis prompt synthesis.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install -e .
