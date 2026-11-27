import hashlib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from .bridge import DualNode
from .engine import HierarchicalSeamDiscoveryEngine


class RealTimeIngestionAdapter:
    """
    Adapter to stream, normalize, and ingest live multi-dimensional time-series metrics
    into the HierarchicalSeamDiscoveryEngine.
    """

    def __init__(self, engine: HierarchicalSeamDiscoveryEngine, domain: str):
        self.engine = engine
        self.domain = domain

    def map_to_simplex(self, raw_vector: List[float]) -> Tuple[float, float, float]:
        if len(raw_vector) < 3:
            raw_vector = list(raw_vector) + [0.0] * (3 - len(raw_vector))

        arr = np.array(raw_vector, dtype=np.float64)
        e_val = float(np.std(arr) / (np.mean(np.abs(arr)) + 1e-5))
        b_val = float(1.0 / (1.0 + np.abs(np.mean(arr))))
        c_val = float(np.max(np.abs(arr)) / (np.sum(np.abs(arr)) + 1e-5))

        e = min(max(e_val, 0.05), 0.90)
        b = min(max(b_val, 0.05), 0.90)
        c = min(max(c_val, 0.05), 0.90)
        return e, b, c

    def ingest_vector(
        self,
        raw_data: List[float],
        step_label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[DualNode]:
        e, b, c = self.map_to_simplex(raw_data)
        return self.engine.ingest_event(
            self.domain, e, b, c, step_label=step_label, metadata=metadata
        )


class TextTopologicalAdapter:
    """
    Converts natural-language documents, research abstracts, or code snippets
    into sequential {E, B, C} simplex trajectories for HierarchicalSeamDiscoveryEngine.
    """

    def __init__(
        self,
        engine: HierarchicalSeamDiscoveryEngine,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        dim: int = 128,
        ema_alpha: float = 0.35,
    ):
        self.engine = engine
        self.embed_fn = embed_fn or self._default_hash_embedder
        self.dim = dim
        self.ema_alpha = ema_alpha

    def _default_hash_embedder(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[^\sA-Za-z0-9_]", text.lower())
        if not tokens:
            return vec

        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        clean_str = " ".join(tokens)
        features.extend(clean_str[i : i + 3] for i in range(max(0, len(clean_str) - 2)))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-12 else vec

    def segment_text(self, text: str, mode: str = "auto") -> List[str]:
        text = text.strip()
        if not text:
            return []

        if mode == "auto":
            code_indicators = sum(
                text.count(ch) for ch in ("{", "}", "def ", "class ", "import ", ";", "=>")
            )
            mode = "code" if code_indicators >= 3 else "prose"

        if mode == "code":
            chunks = [line.strip() for line in text.splitlines() if line.strip()]
        else:
            chunks = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

        if len(chunks) < 3:
            words = text.split()
            step = max(1, len(words) // 3)
            chunks = [
                " ".join(words[i : i + step])
                for i in range(0, len(words), step)
                if words[i : i + step]
            ]
        return chunks

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        return float(np.dot(a, b) / denom)

    def ingest_document(
        self,
        domain: str,
        title: str,
        text: str,
        mode: str = "auto",
        force_promote: bool = True,
    ) -> Optional[DualNode]:
        segments = self.segment_text(text, mode=mode)
        if not segments:
            return None

        self.engine.active_buffers[domain] = []
        running_ema: Optional[np.ndarray] = None
        prev_vec: Optional[np.ndarray] = None
        promoted_nodes: List[DualNode] = []

        for idx, seg in enumerate(segments):
            vec = self.embed_fn(seg)
            if running_ema is None:
                running_ema = vec.copy()
                prev_vec = vec.copy()

            sim_to_ema = max(0.0, self._cosine_sim(vec, running_ema))
            raw_e = 0.25 + 0.55 * sim_to_ema

            sim_to_prev = max(0.0, self._cosine_sim(vec, prev_vec))
            tokens = re.findall(r"\w+", seg.lower())
            unique_ratio = len(set(tokens)) / max(1, len(tokens))
            raw_b = 0.25 + 0.45 * sim_to_prev + 0.20 * (1.0 - abs(unique_ratio - 0.7))

            novelty = 1.0 - sim_to_ema
            pivot_hits = len(
                re.findall(
                    r"\b(however|paradox|breakthrough|unexpected|anomal\w+|exception|raise|catch|while|for|if)\b",
                    seg.lower(),
                )
            )
            raw_c = 0.15 + 0.65 * novelty + min(0.25, 0.08 * pivot_hits)

            running_ema = self.ema_alpha * vec + (1.0 - self.ema_alpha) * running_ema
            prev_vec = vec

            step_label = f"{title}::seg_{idx}_{seg[:28]}..."
            node = self.engine.ingest_event(
                domain=domain,
                raw_e=raw_e,
                raw_b=raw_b,
                raw_c=raw_c,
                step_label=step_label,
                metadata={"segment_text": seg, "segment_index": idx, "doc_title": title},
            )
            if node:
                promoted_nodes.append(node)

        if force_promote and self.engine.active_buffers.get(domain):
            final_node = self.engine.promote_hierarchical_buffer(domain, max_depth=0)
            if final_node:
                promoted_nodes.append(final_node)

        if not promoted_nodes:
            return None

        if len(promoted_nodes) > 1:
            parent_doc = DualNode(
                domain=domain,
                label=f"{title} (FULL_DOC_D1)",
                scale_depth=1,
                sub_nodes=[step for obj in promoted_nodes for step in obj.sub_nodes],
            )
            parent_doc.zoom_out()
            self.engine.object_registry.append(parent_doc)
            return parent_doc

        primary = promoted_nodes[0]
        primary.label = f"{title} ({primary.label})"
        return primary
