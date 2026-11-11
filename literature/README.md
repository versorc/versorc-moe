# VersorC MoE - Literature & Theoretical Grounding

This directory provides the canonical bibliographic references and mathematical foundations supporting the microarchitecture of `versorc-moe`.

---

## Intellectual Property & Copyright Notice

In strict compliance with academic copyright agreements, publisher licensing terms, and fair-use redistribution rules:
- **No copyrighted full-text PDFs or textbooks are redistributed within this repository.**
- All third-party scientific literature is cited formally below using persistent Digital Object Identifiers (DOIs) and official arXiv publication handles.
- Researchers and users can access each publication via their institution's library, open-access publisher repositories, or the DOI links provided.

---

## Primary Grounding Bibliography

### 1. Lattice, Codebook & Ultra-Low Bit Quantization

1. **Sphere Packings, Lattices and Groups (3rd ed.)**
   - *Authors:* J. H. Conway, N. J. A. Sloane
   - *Publisher:* Springer-Verlag (1999)
   - *DOI:* [10.1007/978-1-4757-6568-7](https://doi.org/10.1007/978-1-4757-6568-7)
   - *VersorC Relevance:* Theoretical basis for $E_8$ and Leech lattice vector quantization and codebook packing.

2. **MADDNESS: Optimal In-Memory Vector Operations without ALU Multiplications**
   - *Authors:* B. Davis, D. Blalock
   - *Conference:* International Conference on Machine Learning (ICML 2021)
   - *arXiv:* [arXiv:2106.10860](https://arxiv.org/abs/2106.10860)
   - *VersorC Relevance:* In-register look-up table (LUT) dot-product formulation avoiding floating-point ALU multiplications.

3. **QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks**
   - *Authors:* A. H. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa
   - *Preprint:* arXiv (2024)
   - *arXiv:* [arXiv:2402.04396](https://arxiv.org/abs/2402.04396)
   - *VersorC Relevance:* Randomized Hadamard orthogonal transforms for outlier weight suppression.

---

### 2. Contextual Sparsity & Sparse MoE Prefetching

4. **PowerInfer: Fast Large Language Model Serving with a Sparsity-Aware Engine**
   - *Authors:* Y. Song, et al.
   - *Conference:* ACM Symposium on Operating Systems Principles (SOSP 2024)
   - *arXiv:* [arXiv:2312.12456](https://arxiv.org/abs/2312.12456)
   - *VersorC Relevance:* Hybrid host CPU/accelerator tiered execution and hot/cold neuron separation.

5. **Déjà Vu: Contextual Sparsity for Efficient LLMs at Inference Time**
   - *Authors:* Z. Liu, et al.
   - *Conference:* International Conference on Machine Learning (ICML 2023)
   - *arXiv:* [arXiv:2310.17157](https://arxiv.org/abs/2310.17157)
   - *VersorC Relevance:* Lookahead asynchronous prefetching of sparse activation sets ($L+1$ prefetch).

---

### 3. Hyperdimensional Computing & Non-Euclidean Geometry

6. **Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Vectors**
   - *Author:* P. Kanerva
   - *Journal:* Cognitive Computation (2009)
   - *DOI:* [10.1007/s12559-009-9009-8](https://doi.org/10.1007/s12559-009-9009-8)
   - *VersorC Relevance:* ARX deterministic register indexing and Kanerva sparse memory mapping (`versorc-arx-hash`).

7. **Riemannian Manifolds: An Introduction to Curvature**
   - *Author:* J. M. Lee
   - *Publisher:* Springer (1997)
   - *DOI:* [10.1007/b98852](https://doi.org/10.1007/b98852)
   - *VersorC Relevance:* Poincaré hyperbolic ball $\mathbb{B}^n$ geodesic distances and Einstein midpoint calculation (`versorc-sys`).

---

### 4. Memory Hierarchies & Low-Level Hardware Systems

8. **What Every Programmer Should Know About Memory**
   - *Author:* U. Drepper
   - *Publisher:* Red Hat (2007)
   - *VersorC Relevance:* 64-byte CPU cache-line alignment, transparent huge pages (2 MB THP), and translation lookaside buffer (TLB) miss minimization.

9. **Computer Architecture: A Quantitative Approach (6th ed.)**
   - *Authors:* J. L. Hennessy, D. A. Patterson
   - *Publisher:* Morgan Kaufmann (2017)
   - *VersorC Relevance:* Memory-wall mitigation, instruction-level parallelism (ILP), and memory strata bandwidth budgeting.
