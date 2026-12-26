# 🌌 HyperTreeSearch — Hyperbolic Vector Index for Hierarchical RAG (48x Compression)

**HyperTreeSearch** is a lightweight Python SDK and local search engine that compresses vector embeddings for hierarchical documentation, codebases, and knowledge trees by **24x–96x** using non-Euclidean geometry (Poincaré Ball model).

## Why Hyperbolic Geometry?
Standard RAG systems store embeddings in flat Euclidean space $(\(\mathbb{R}^{384}\)$ or $\(\mathbb{R}^{1536}\))$, consuming gigabytes of RAM. However, codebases, Markdown docs, and product catalogs are **trees**. Because volume in hyperbolic space grows exponentially with radius, projecting embeddings into a low-dimensional Poincaré Ball $(\(\mathbb{B}^d_c\))$ preserves tree structure without distortion.

## Benchmark Results (Zero-Leakage 80/20 Train/Test, 10 seeds, $D=8$)

Comparing **Poincaré Ball projection** against **Unsupervised PCA** and a **Supervised Euclidean MLP** (identical architecture & Cross-Entropy loss) on unseen tree edges (`Test Recall@3`):

| Dataset Topology | Nodes | PCA (8D) | Supervised Euclidean MLP (8D) | **Poincaré Ball (8D, Ours)** | Wilcoxon p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Real Code AST (`geoopt`) | 57 | 0.028 ± 0.037 | 0.122 ± 0.055 | **0.486 ± 0.067** | `p = 0.0020` |
| Shallow Wide Tree (`r=5, h=3`) | 156 | 0.015 ± 0.013 | 0.110 ± 0.038 | **0.291 ± 0.065** | `p = 0.0020` |
| Balanced Tree (`r=3, h=5`) | 364 | 0.004 ± 0.004 | 0.055 ± 0.021 | **0.106 ± 0.023** | `p = 0.0020` |
| Complex Hierarchy (`r=4, h=4`) | 341 | 0.010 ± 0.007 | 0.053 ± 0.028 | **0.138 ± 0.042** | `p = 0.0020` |
| Deep Binary Tree (`r=2, h=8`) | 511 | 0.005 ± 0.005 | 0.056 ± 0.020 | **0.079 ± 0.018** | `p = 0.0840` |

### Scale & Latency Profiling (100,000 documents)
- **Embedding Matrix RAM:** `146.5 MB` (384D) $\rightarrow$ **`3.1 MB`** (8D) (**47.3x reduction**)
- **Search Latency (CPU):** `13.67 ms` (384D) $\rightarrow$ **`5.30 ms`** (8D) (**2.6x faster**)

## ⚙️ How to Choose Target Dimension ($D$) & Compression Math

### Why does `8D` give `48x` compression while `12D` gives `32x`?
The base text encoder (`MiniLM`) outputs dense Euclidean vectors of size **$D_{\text{in}} = 384$** (`float32`). The compression ratio is directly determined by the target Poincaré ball dimension $D_{\text{out}}$:

$$\text{Compression Ratio} = \frac{D_{\text{in}}}{D_{\text{out}}}$$

* **$D = 4$:** $384 / 4 = \mathbf{96\times}$ memory reduction
* **$D = 8$:** $384 / 8 = \mathbf{48\times}$ memory reduction *(recommended default)*
* **$D = 12$:** $384 / 12 = \mathbf{32\times}$ memory reduction
* **$D = 16$:** $384 / 16 = \mathbf{24\times}$ memory reduction

*(Note: When paired with larger encoders like OpenAI `1536D`, projecting to `8D` yields **$192\times$** compression).*

### Guidelines for Choosing $D$
1. **$D = 4$ (Extreme Edge / Mobile):** Best when RAM is strictly limited and preserving high-level folder/category hierarchy is more important than fine-grained text nuances.
2. **$D = 8\text{–}12$ (Balanced Production RAG):** Optimal sweet spot. Provides enough degrees of freedom to preserve **both** deep tree structures and subtle semantic differences between sibling documents without hitting `float32` boundary precision limits ($\|x\| \to 1$).
3. **$D = 16\text{–}32$ (Large & Complex Graphs):** Recommended for massive repositories ($10,000+$ nodes) or DAG-like documentation with heavy cross-linking.

## Quickstart (3 lines of code for AI Developers)

```python
from hypertree_sdk import HyperbolicRAG

rag = HyperbolicRAG(dim=8)
rag.ingest_folder("./docs")  # Automatically parses folders, Markdown headers (#, ##), and Python AST
rag.save("index.htree")

# Instant retrieval for LLM / AI Agents:
context = rag.get_context("How does Poincaré exponential map work?", top_k=3)
