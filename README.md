# Topological Seam Discovery Engine (Unified Suite)

**Object-Arrangement Duality • 3+1 Conserved Seam Kernel • Cross-Domain Analogy & Void Discovery**

A lightweight, pure-Python + NumPy computational framework for extracting scale-invariant topological signatures from multi-modal streams (natural language, source code, and numeric telemetry), matching structural analogies across unrelated domains, and detecting unvisited $H_2$ topological voids.

[![Open In Colab](https://google.com)](https://google.com<YOUR-USERNAME>/topological-seam-discovery-engine/blob/main/notebooks/Topological_Seam_Discovery_Engine.ipynb)

---

## Core Architecture

1. **Object-Arrangement Duality (`DualNode` & `TopologyBridge`)**
   - **`DualNode`**: Toggles seamlessly between an **Object** view (`zoom_out()`, represented by a compressed 9D topological signature) and an **Arrangement** view (`zoom_in()`, represented by its internal relational trajectory).
   - **`TopologyBridge`**: Computes 9-dimensional scale-invariant signatures (`[mean_E, mean_B, mean_C, mean_shear, mean_sdi, H0_dispersion, H1_loop_strength, H2_void_tension, persistence_ratio]`) using **pre-damped simplex trajectories** (`pre_E`, `pre_B`, `pre_C`) so shock damping never collapses genuine hollow voids.

2. **Conserved 3+1 Seam & Fractal Kernels (`ConservedSeamCore` & `FractalSeamKernel`)**
   - Maintains conservation across Efficiency ($E$), Balance ($B$), Change ($C$), and Observer ($O$) weights ($E + B + C + O = 1.0000$).
   - Supports multi-scale shock escalation from micro (`depth=0`) to macro (`depth=1`) kernels.

3. **Hierarchical Discovery Engines (`TopologicalSeamDiscoveryEngine` & `HierarchicalSeamDiscoveryEngine`)**
   - Performs dynamic boundary slicing (`unified_cut`), concept promotion into `DualNode` objects, cosine-similarity cross-domain analogy matching, and $H_2$ void detection.

4. **Multi-Modal Ingestion Adapters**
   - **`RealTimeIngestionAdapter`**: Maps multi-dimensional numeric vectors (IoT, neural, or sensor telemetry) onto the $\{E, B, C\}$ simplex.
   - **`TextTopologicalAdapter`**: Segments prose or source code, embeds chunks via blake2b feature hashing (or a custom `embed_fn`), and tracks semantic drift and novelty pivots.

5. **Unified Search & LLM Void Hypothesis Synthesizer (`UnifiedTopologicalSearch`)**
   - Routes cross-domain analogy queries (`search_by_analogy`), negative-space void scans (`search_for_discoveries`), scale inspection (`zoom_inspect`), and generates structured prompts (`generate_void_hypothesis_prompt`) to hypothesize missing stabilizing elements.

---

## Quickstart

### Run in Google Colab
Click the **Open In Colab** badge above (after replacing `<YOUR-USERNAME>`) and select **Runtime -> Run all**.

### Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com<YOUR-USERNAME>/topological-seam-discovery-engine.git
   cd topological-seam-discovery-engine
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run the notebook:
   ```bash
   jupyter notebook notebooks/Topological_Seam_Discovery_Engine.ipynb
   ```

---

## Example Verification Workflow
The included end-to-end verification suite demonstrates:
- Ingesting a **biology abstract** (`Mitochondrial_Phase_Shift`), a **distributed systems code snippet** (`Stream_Deadlock_Handler`), a **cyclic systems theory essay** (`Governance_Pendulum`), and **live sensor telemetry**.
- Discovering structural isomorphism between biological phase shifts and software deadlock cascades.
- Flagging the unvisited equilibrium center inside the cyclic governance trajectory and generating an LLM hypothesis prompt to close the $H_2$ void.

## License
MIT License
