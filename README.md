**RESEARCH ARTICLE & CODE COMPANION** · December 21, 2026

# Resolving Multi-LLM Semantic Collapse and Hardening Self-Evolving Skill Agents

**Nicholas Michael Kloster**  
[Nuclide Research](https://www.nuclide-research.com/research) · `nicholas@nuclide-research.com`

**[Download Manuscript (`paper.pdf`)](./paper.pdf)** · **[LaTeX Source (`paper/paper.tex`)](./paper/paper.tex)** · **[Reference Operators (`src/`)](./src/cluster_bandpass_kkt.py)** · **[Run Proof Packet (`verify_proof_packet.py`)](./verify_proof_packet.py)** · **[Web Reader](https://papers.nuclide-research.com/cluster-bandpass-kkt-semantic-collapse/)**

---

## Abstract

Multi-agent large language model (LLM) systems increasingly coordinate through recursive dialogue and autonomous tool execution, yet the distribution-level mechanics governing when agent teams collapse onto repetitive ideas or compound shared errors remain poorly specified. Two consecutive articles in the December 2026 issue of *Nature Machine Intelligence* (Volume 8, pp. 1901-1911 and pp. 1912-1926) empirically bracket this boundary. In closed-loop conversation across 10 foundation models and 200 to 1,000 rounds, Kong, Lai, Piao, and Evans showed that cumulative vocabulary climbs steadily while sentence embeddings stall near the opening turn (mean cosine distance `0.192 +/- 0.056`), defeating 13 decoding, prompting, steering, and reinforcement-learning interventions<sup>1,2</sup>. Immediately following, Huang, Chen, Fei, Li, Schwaller, and Ceder introduced CASCADE, demonstrating that breaking the closed loop with 16 Model Context Protocol (MCP) introspection and execution tools plus persistent skill memory lifts GPT-5 from `35.63%` to `94.54%` on `SciSkillBench` and lifts GPT-4.1-mini from `72.78%` to `96.6%` via transferred skill memory<sup>3</sup>, while remaining exposed to crash-triggered routing, three-clone same-backbone debugger consensus errors, oracle-dependent memory writes, and unisolated web-to-shell tool chains. Here we derive a closed-form distribution control framework that acts prior to token or action sampling. Projecting a capped-Tsallis variational policy onto connected components of the active-subgraph semantic Laplacian eliminates sub-floor tail-noise leakage (`0.00%` versus `45.85%-88.15%` under softmax), prevents surface paraphrases from bypassing probability caps (`5.855` coherent Vendi diversity versus `1.000` under token-level caps and `0.026-0.370` under softmax), halts stagnant closed loops after `10-11` rounds (`96.3%-96.7%` fewer wasted rounds), and prevents single-backbone three-debugger majority voting from amplifying non-crashing domain misconceptions (`70.0%` to `78.4%`). This repository contains the compiled manuscript, LaTeX source, zero-dependency Python reference operators, machine-checked SymPy proofs, and deterministic 300-round ablation suite.

![Live 300-round semantic manifold evolution across three control regimes](./figures/semantic_collapse_vs_bandpass.gif)

> **Animation 1 | Three-hundred-round multi-LLM evolution across the 2D semantic concept manifold.** Each circle represents a distinct situation-model meaning cluster surrounded by eight surface paraphrases. **a**, Under closed-loop softmax ($`T = 1.0`$), agents rapidly lock into a single dominant cluster while leaking `45.9%` probability mass into subword tail noise (crimson crosses), even as cumulative surface vocabulary climbs past `78%`. **b**, Under an unquotiented per-token cap ($`p_i \le 0.20`$, Theorem 1), tail noise vanishes (`0.0%`), yet all eight paraphrases of the dominant cluster absorb `0.125` each (`8 x 0.125 = 1.00`), collapsing Vendi diversity to `1.00`. **c**, Projecting the bandpass policy onto active-subgraph Laplacian clusters (Theorem 2) paired with bicameral retrieval (Theorem 3) sustains `5-6` distinct meaning clusters every round with `0.0%` tail-noise leakage.

---

## Introduction

A central premise of multi-agent artificial intelligence is that groups of interacting language models can debate, critique, and refine candidate solutions beyond the reach of a single model pass. Empirical evidence from consecutive studies in *Nature Machine Intelligence* Volume 8 shows that this premise holds or fails along a sharp information-theoretic boundary.

When multiple LLMs converse in a sealed loop without external runtime feedback, surface lexical variety decouples from conceptual movement<sup>1,2</sup>. Across 73 experimental conditions and up to 1,000 interaction rounds, Kong et al. found that high-frequency head tokens survive at a pooled rate of `0.922` compared with `0.174` for rare tail tokens, locking trajectories near their first 10 rounds (`0.367` semantic distance in four-LLM groups versus `0.507` in matched human threads). Attempts to force exploration by raising softmax temperature from `T = 0` to `T = 2` inflated unique vocabulary `21x` to `36x` while further lowering within-run semantic diversity, and diversity-targeted reinforcement learning increased cross-run separation only by degenerating into run-specific repetitive sequences<sup>1</sup>.

Conversely, Huang et al. demonstrated in CASCADE that coupling an orchestrator, a single-pass `SimpleSolver`, and a multi-agent `DeepSolver` to external Python introspection tools, compiler tracebacks, package knowledge graphs, and persistent skill databases unlocks sustained capability growth across 18,792 `SciSkillBench` runs<sup>3</sup>. Holding the exact 16 MCP tools fixed on GPT-5, structured introspection and parallel debugging raised accuracy from `82.76%` (OpenClaw) and `85.34%` (Codex CLI) to `94.54%`. Even in this open-loop regime, however, four control vulnerabilities remain visible in the published experiments:

1. **Post-crash escalation:** `SimpleSolver` must generate code, install dependencies, execute, and crash before escalating to `DeepSolver`, relying on uncalibrated prompt self-judgment to detect task ambiguity.
2. **Clone-consensus blind spots:** `DeepSolver` runs three parallel `Debug Agents` on the same underlying LLM backbone and prefers identical outputs (p. 1922 of ref. 3). When a domain misconception does not raise a runtime exception, such as querying ground-state $`\text{CoO}_2`$ rather than topotactically delithiating $`\text{LiCoO}_2`$ (Fig. 5a, pp. 1919-1920 of ref. 3), all three clones share the same prior bias and pass the wrong physical polymorph until a human researcher intervenes.
3. **Oracle-gated skill memory:** Benchmark memory accumulation (`Self-Mem` and `Trans-Mem`) recorded solutions only after the benchmark evaluator or a human user confirmed correctness, leaving open how autonomous deployments prevent non-crashing erroneous scripts from polluting persistent memory.
4. **Direct web-to-execution pipelines:** Chaining `extract_code_from_url` directly into `install_dependencies`, `execute_shell_command`, and robotic $`400\,^\circ\text{C}`$ synthesis hardware (`AlabOS`) required manual code inspection to guard against indirect prompt injection and untrusted package execution (p. 1918 of ref. 3).

This study proves that closed-loop semantic collapse and open-loop consensus failures stem from the same missing control layer: pre-sampling geometry over semantic equivalence classes and strict separation between distribution measurement, external evidence, memory updates, and physical or shell actuation<sup>4-8</sup>.

![Three-regime architectural comparison](./figures/architecture_schematic.png)

> **Fig. 1 | Architectural comparison of closed-loop dialogue, unfirewalled open-loop skill agents, and cluster-quotiented bicameral control.** **a**, Sealed multi-LLM loops<sup>1,2</sup> trade dominant head-token lock-in (`0.922` survival) against subword tail noise (`45.9%-88.2%`), inflating surface vocabulary while stalling semantic embeddings near Turn 1 ($`d_{\cos} = 0.192 \pm 0.056`$). **b**, Open-loop skill acquisition in CASCADE<sup>3</sup> breaks closed-loop stasis with 16 MCP tools and persistent memory (`94.5%-96.6%` on `SciSkillBench`), yet remains exposed to crash-triggered routing, same-backbone clone consensus ($`D_3 = 0`$, `70.0% -> 78.4%` error boost), oracle-dependent memory writes, and direct URL-to-shell tool chains. **c**, Pre-sampling Laplacian quotienting, cluster-level bandpass allocation, counterfactual retrieval checks, and cross-family debugger slating resolve both failure regimes.

---

## Results

### Why temperature scaling and per-token caps fail

Let $`\mathcal{X} = \lbrace x_1, \dots, x_N \rbrace`$ denote a model vocabulary or discrete candidate action space ($`N \in [5 \times 10^4, 2.5 \times 10^5]`$) with next-step probability vector $`\mathbf{p} \in \Delta^{N-1}`$ induced by logits $`Q(x)`$. Counting candidates above a probability watermark $`\tau \in (0, 1)`$ defines **Accessible Volume**<sup>4,7</sup>, $`A_\tau(\mathbf{p}) = \sum_{i=1}^N \mathbf{1}[p_i > \tau] \le \lceil 1/\tau \rceil - 1`$, which generates smooth diversity functionals through the layer-cake identity $`\mathcal{K}_\phi(\mathbf{p}) = \int_0^1 \phi'(\tau) A_\tau(\mathbf{p})\,d\tau = \sum_{i=1}^N \phi(p_i)`$.

Under Shannon entropy ($`\phi(u) = -u \ln u`$), the weighting kernel $`-\phi'(\tau) = -(1 + \ln \tau)`$ diverges to $`+\infty`$ as $`\tau \to 0^+`$. Because standard softmax $`p_T(x) \propto \exp(Q(x)/T)`$ assigns strictly positive mass to every subword in $`\mathcal{X}`$, raising $`T`$ suppresses the dominant mode only by leaking large total probability across tens of thousands of sub-watermark tail tokens (`45.85%` tail leak at $`T = 1.0`$ and `88.15%` at $`T = 1.6`$ in our 100,192-token benchmark). In recursive multi-agent dialogue, noisy subword perturbations break local coherence and trigger restorative conditioning in the next turn, pulling the conversation back onto high-prior attractors while inflating cumulative word counts.

Truncating the tail and capping individual token probabilities ($`p_i \le \tau_{\max}`$) removes tail noise but exposes a second failure mode formalized in **Theorem 1 (Synonym-Splitting Bypass)**: whenever a dominant semantic concept $`\mathcal{C}_1`$ admits $`S \ge \lceil 1/\tau_{\max} \rceil`$ surface paraphrases with comparable logits, a permutation-invariant token cap assigns $`1/S \le \tau_{\max}`$ to each paraphrase within $`\mathcal{C}_1`$ and `0` to every competing concept. Aggregate concept probability returns to $`P(\mathcal{C}_1) = \min(1, S\tau_{\max}) = 1`$, collapsing situation-model Vendi diversity to `1.000` despite `0.00%` tail leak.

![Mechanism of tail-noise leakage and synonym-splitting token-cap bypass](./figures/synonym_bypass_mechanism.png)

> **Fig. 2 | Tail-noise leakage and synonym-splitting bypass of per-token probability caps (Theorem 1) versus cluster-quotiented bandpass control (Theorem 2).** **a**, Aggregate probability mass across five semantic concepts (where Concept 1 admits eight surface paraphrases) and `100,000` subword tail tokens at $`\tau_{\max} = 0.20`$. High-temperature softmax ($`T = 1.6`$) leaks `88.2%` into subword tail noise; per-token capping eliminates tail noise but allows eight paraphrases of Concept 1 (`8 x 0.125 = 1.00`) to monopolize all probability mass; cluster-quotiented bandpass caps aggregate mass at `0.20` per meaning cluster across Concepts 1-5. **b**, Exact situation-model Vendi diversity as paraphrase multiplicity $`S = |\mathcal{C}_1|`$ increases from `1` to `12`. Per-token capping collapses monotonically to `1.0` for all $`S \ge \lceil 1/\tau_{\max} \rceil = 5`$, whereas cluster-quotiented bandpass guarantees $`V_1 \ge 1/\tau_{\max} = 5.0`$ for all $`S`$.

### Sustaining conceptual diversity via cluster-quotiented bandpass control

To prevent surface paraphrases from masquerading as independent options, we first restrict attention to the $`A_\tau(\mathbf{p})`$ active superlevel candidates (at $`\tau = 0.02`$, at most 49 candidates regardless of total vocabulary size $`N`$) and form the active-subgraph semantic Laplacian $`L_\tau(\mathbf{p}) = D_\tau - S_\tau`$ from pairwise candidate similarity $`S_{ij} \in [0, 1]`$<sup>6</sup>. Evaluating the heat trace

```math
V_{\tau,t}(\mathbf{p}; L) = \mathrm{Tr}_{\mathrm{Ran}(\Pi_\tau)}\!\left(e^{-t L_\tau(\mathbf{p})}\right) \longrightarrow C_\tau(\mathbf{p}) = \dim\ker\bigl(L_\tau(\mathbf{p})\bigr) \quad (t \to \infty)
```

collapses surface synonyms onto $`m = C_\tau(\mathbf{p})`$ connected meaning clusters $`\lbrace \mathcal{C}_1, \dots, \mathcal{C}_m \rbrace`$ in under 1 ms without invoking secondary LLM judges. Aggregating cluster evidence $`Q_{\text{clust}}(\mathcal{C}_c) = \ln \sum_{x \in \mathcal{C}_c} \exp(Q(x))`$ and solving the capped-Tsallis variational problem ($`\alpha > 1`$) across clusters yields the **Cluster-Quotiented Bandpass KKT** policy:

```math
P^{\ast}(\mathcal{C}_c) = \mathrm{clip}\!\left(\left[\frac{(\alpha - 1)\bigl(Q_{\text{clust}}(\mathcal{C}_c) - \mu^{\ast}\bigr)}{\alpha \lambda}\right]_+^{\frac{1}{\alpha - 1}},\, 0,\, \tau_{\max}\right), \qquad \sum_{c=1}^{m} P^{\ast}(\mathcal{C}_c) = 1.
```

**Theorem 2** proves that $`P^{\ast}`$ is unique (found to $`10^{-12}`$ precision via 48-step bisection on the scalar Lagrange multiplier $`\mu^{\ast}`$ in `< 0.35 ms`), assigns exact zero probability (`0.00%` tail leak) to all clusters below $`\mu^{\ast}`$, activates at least $`\lceil 1/\tau_{\max} \rceil`$ distinct meaning clusters, and enforces a strict Vendi diversity lower bound $`V_1(P^{\ast}) \ge V_2(P^{\ast}) \ge 1/\tau_{\max}`$ independent of vocabulary size $`N`$ or paraphrase multiplicity $`S`$.

![Five-regime 300-round multi-LLM semantic collapse ablation](./figures/ablation_overview.png)

> **Fig. 3 | Five-regime multi-LLM semantic collapse ablation across 300 recursive rounds ($`M = 24`$ semantic clusters $`\times`$ $`S = 8`$ paraphrases plus $`10^5`$ tail subwords, $`\tau = 0.02`$, $`\alpha = 2.0`$, $`\tau_{\max} = 0.20`$).** **a**, Deduplicated meaning-cluster trajectories $`V_{\tau,t}(\mathbf{p}; L)`$. Closed-loop softmax ($`T = 1.0`$ and $`T = 1.6`$) and unquotiented token-level bandpass capping collapse onto a single attractor ($`V_{\tau,t} = 0.959`$), crossing the bicameral stagnation threshold by rounds 10-11, whereas cluster-quotiented bandpass control sustains `5.504` active clusters and open-loop bicameral retrieval reaches `6.037`. **b**, Round-300 coherent situation-model Vendi diversity compared against sub-floor tail-noise leakage. Softmax trades dominant-mode collapse (`45.9%` tail leak, Vendi `0.370`) against high-temperature noise (`88.2%` tail leak, Vendi `0.026`), and token-level capping succumbs to synonym splitting (Vendi `1.000`), whereas cluster-quotiented policies hold tail leak at `0.0%` and exceed the theoretical $`1/\tau_{\max} = 5.0`$ floor (`5.855` and `6.818`).

**Table 1 | Five-regime 300-round recursive multi-LLM benchmark (`SHA-384: 8b1b982a995df1f2`).**

| Decoding & Control Regime | Cumulative Surface Lexicon | Sub-Floor Tail Leak | Top Cluster Mass $`P(\mathcal{C}_1)`$ | Active Clusters $`V_{\tau,t}`$ | Coherent Vendi Score | Stagnation Gate Action |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Closed-Loop Softmax ($`T = 1.0`$) | `78.6%` | `45.85%` | `0.5415` | `0.959` | `0.370` | Halt at `r = 11` (`96.3%` rounds saved) |
| Closed-Loop Softmax ($`T = 1.6`$) | `92.8%` | `88.15%` | `0.1185` | `0.959` | `0.026` | Halt at `r = 10` (`96.7%` rounds saved) |
| Token-Level Bandpass Cap (no cluster quotient) | `55.4%` | `0.00%` | `1.0000` | `0.959` | `1.000` | Halt at `r = 10` (`96.7%` rounds saved) |
| **Cluster-Quotiented Bandpass ($`\tau_{\max} = 0.20`$)** | **`60.3%`** | **`0.00%`** | **`0.2000`** | **`5.504`** | **`5.855`** | **Sustained exploration (300/300)** |
| **Bicameral Open-Loop Control** | **`63.8%`** | **`0.00%`** | **`0.1888`** | **`6.037`** | **`6.818`** | **Verified external retrieval** |

### Causal ceilings in closed loops and bicameral stopping

While cluster-quotiented bandpass control prevents premature mode collapse across a model ensemble's pre-trained latent manifold, **Theorem 3** establishes via the Data Processing Inequality ($`I(Z; S_r) \le I(Z; S_0)`$ along any closed Markov chain $`Z \to S_0 \to S_1 \to \dots \to S_r`$) that no inference-only decoding rule can reduce causal uncertainty about an external physical variable or runtime state $`Z`$ omitted from the initial prompt. This bound explains why CASCADE's external compiler and package-introspection tools are structurally necessary for novel skill acquisition<sup>3</sup>.

Rather than allowing multi-agent loops to burn hundreds of lexically varied turns after conceptual exploration has exhausted $`S_0`$, our **Bicameral Policy Gate** halts closed-loop dialogue as soon as deduplicated cluster volume $`V_{\tau^{\ast},t}`$ falls below the cost-calibrated floor and inter-agent forecast disagreement vanishes (rounds 10-11 in Table 1, eliminating `96.3%-96.7%` of dead self-talk). External documents, tool outputs, or retrieved memories $`d`$ are admitted as genuine evidence only when **counterfactual citation ablation**, $`\Delta V_{\tau^{\ast},t}^{\text{cite}}(d) = V_{\tau^{\ast},t}(\mathbf{p}_{\text{no-src}}; L) - V_{\tau^{\ast},t}(\mathbf{p}_{\text{with-src}(d)}; L) \neq 0`$, confirms that $`d`$ perturbs the active meaning-cluster geometry.

### Preventing clone-majority error amplification in tool-using agents

Finally, **Theorem 4** analyzes parallel self-verification architectures such as CASCADE's `DeepSolver`, which dispatches three parallel `Debug Agents` on the same backbone model and selects identical outputs<sup>3</sup>. Suppose a shared backbone prior assigns probability $`p \in (0.5, 1)`$ to a syntactically valid, non-crashing domain misconception. Across $`K = 3`$ independent draws from that identical prior ($`\mathbf{p}^{(1)} = \mathbf{p}^{(2)} = \mathbf{p}^{(3)} = \mathbf{p}`$), population forecast disagreement is identically zero ($`D_3 = \frac{1}{3}\sum_{k=1}^3 \Vert \mathbf{p}^{(k)} - \bar{\mathbf{p}}\Vert _2^2 = 0`$), masking shared bias behind apparent consensus, while majority-identical selection commits the error with probability

```math
P_{\text{maj}}(\text{err}) = p^3 + 3p^2(1 - p) = p + p(1 - p)(2p - 1) > p \qquad \forall\, p \in (0.5, 1).
```

At a `70.0%` base misconception rate, three-clone consensus raises the error rate to `78.4%`. Combining architecturally distinct model families ($`\mathbf{p}^{(1)} \neq \mathbf{p}^{(2)} \Rightarrow D_K > 0`$) with cluster-quotiented bandpass slating ($`\tau_{\max} \le 1/K`$, seeding each debugger from a distinct $`\ker(L_\tau)`$ meaning cluster) eliminates duplicate clone trajectories, while counterfactual memory auditing and MCP execution sandboxing harden open-loop skill pipelines (Fig. 4, Animation 2, and Table 2).

![Lexical-semantic dissociation and clone-majority error amplification](./figures/bicameral_and_clone_amplification.png)

> **Fig. 4 | Lexical-semantic dissociation under bicameral halting (Theorem 3) and single-backbone clone-majority error amplification (Theorem 4).** **a**, Cumulative surface vocabulary usage rises to `78.6%` ($`T = 1.0`$) and `92.8%` ($`T = 1.6`$) even after coherent Vendi diversity collapses near Round 10; halting at the bicameral stagnation threshold (`r = 11`, shaded region) eliminates `96.3%` of ungrounded closed-loop turns. **b**, Exact majority-consensus error probability $`P_{\text{maj}}(\text{err}) = p^3 + 3p^2(1 - p)`$ across $`K = 3`$ (and $`K = 5`$) clones of a single model backbone ($`D_K = 0`$). While voting reduces low-rate random slips ($`p < 0.5`$), it strictly amplifies systematic architectural or domain misconceptions ($`p > 0.5`$, pushing a `70.0%` prior bias to `78.4%` at $`K = 3`$ and `83.7%` at $`K = 5`$).

![Animated Laplacian synonym quotienting and cross-family debugger slating](./figures/laplacian_and_clone_voting.gif)

> **Animation 2 | Step-by-step Laplacian meaning-cluster quotienting and cross-family debugger slating.** **a**, Superlevel filtering ($`\tau = 0.02`$) strips `100,000` subword tail fragments in `< 0.1 ms`, after which the active-subgraph similarity Laplacian $`L_\tau = D_\tau - S_\tau`$ merges surface paraphrases into five connected meaning clusters capped at $`P^{\ast}(\mathcal{C}_c) \le 0.20`$. **b**, Replacing three identical-backbone clone debuggers ($`D_3 = 0`$) with cross-family debuggers seeded from distinct meaning clusters ($`D_K > 0`$, $`\tau_{\max} \le 1/3`$) prevents shared-prior majority amplification prior to counterfactual skill-memory verification.

**Table 2 | Hardening CASCADE-class skill-acquisition agents<sup>3</sup> against silent consensus, memory, and execution failures.**

| CASCADE Pipeline Stage (pp. 1912-1926) | Failure Mode Observed in Ref. 3 | Distribution-Level & Systems Resolution |
| :--- | :--- | :--- |
| Crash-driven `SimpleSolver -> DeepSolver` escalation | Generates, installs, and crashes code before escalating; relies on prompt self-judgment for ambiguity | Pre-execution white-box distribution gate ($`A_\tau`$, quartic sharpness $`\Vert \mathbf{p}\Vert _4`$) routes single-pass local execution, user clarification, or multi-agent escalation in `< 1 ms`. |
| Three same-backbone `Debug Agents` majority selection | Amplifies non-crashing domain misconceptions (`70.0% -> 78.4%`, Theorem 4; $`\text{Li}_x\text{CoO}_2`$ polymorph miss in Fig. 5a) | Cross-family forecast disagreement ($`D_K > 0`$) paired with cluster-quotiented bandpass slating ($`\tau_{\max} \le 1/3`$) assigns each debugger to an orthogonal meaning cluster. |
| Benchmark-oracle `Self-Mem` and `Trans-Mem` writes | Requires ground-truth benchmark grader or manual human approval to prevent memory poisoning | Oracle-free counterfactual retrieval audit ($`\Delta V_{\tau^{\ast},t}^{\text{cite}}(d) \neq 0`$) combined with deterministic post-condition assertions before persisting skills. |
| `extract_code_from_url -> install_dependencies -> execute_shell_command` | Exposes indirect prompt-injection and supply-chain path from scraped web code into shell and $`400\,^\circ\text{C}`$ `AlabOS` hardware | Bicameral separation between untrusted external measurements and privileged actions enforced via an isolated MCP content-disarm firewall ([`kevlar`](https://github.com/Nicholas-Michael-Kloster/kevlar)). |

---

## Methods & What Is in This Repository

This repository is organized as a self-contained, zero-API-cost companion package so that every symbolic proof, numerical figure, and control operator in the paper can be inspected, imported, or re-verified locally in under two seconds.

```text
multi-llm-semantic-collapse/
├── paper.pdf                                      # Compiled 5-page manuscript (ready to read or print)
├── paper/
│   └── paper.tex                                  # Self-contained LaTeX source (Theorems 1-4, TikZ plots, tables)
├── src/
│   ├── __init__.py
│   └── cluster_bandpass_kkt.py                    # Zero-dependency Python implementation of all core operators
├── verify_proof_packet.py                         # SymPy symbolic proof checker + 300-round 5-regime benchmark
├── evidence/
│   ├── benchmark_ablation.json                    # Deterministic 300-round trajectory data & proof residuals
│   └── SHA384SUMS                                 # Cryptographic SHA-384 integrity manifest
├── figures/
│   ├── semantic_collapse_vs_bandpass.gif          # 300-round 2D semantic manifold animation (Animation 1)
│   ├── architecture_schematic.png                 # Three-regime architectural comparison diagram (Fig. 1)
│   ├── synonym_bypass_mechanism.png               # Tail-leak & Theorem 1 synonym-bypass curves (Fig. 2)
│   ├── ablation_overview.png                      # 300-round cluster trajectories & Vendi summary (Fig. 3)
│   ├── bicameral_and_clone_amplification.png      # Bicameral halting & Theorem 4 clone S-curve (Fig. 4)
│   └── laplacian_and_clone_voting.gif             # 4-step Laplacian quotienting & debugger animation (Animation 2)
├── scripts/
│   ├── generate_figures.py                        # Reproduces Figs. 1-4 directly from benchmark_ablation.json
│   └── generate_animations.py                     # Reproduces Animations 1-2 as palette-optimized GIFs
└── LICENSE                                        # MIT License (code) and CC-BY-4.0 (manuscript & figures)
```

### Guide to the components

1. **Manuscript ([`paper.pdf`](./paper.pdf) and [`paper/paper.tex`](./paper/paper.tex)):**  
   Contains the complete mathematical derivations, formal proofs of Theorems 1-4, vector PGFPlots visualizations, and point-by-point concordance with Kong et al.<sup>1,2</sup> and Huang et al.<sup>3</sup>. Compiling `paper/paper.tex` with `pdflatex` reproduces `paper.pdf` with no external TeX packages beyond standard TeX Live (`amsmath`, `booktabs`, `pgfplots`, `hyperref`).

2. **Reference Python operators ([`src/cluster_bandpass_kkt.py`](./src/cluster_bandpass_kkt.py)):**  
   Pure Python standard-library implementation (`math`, `typing`) with zero third-party runtime dependencies:
   - `accessible_volume(probs, tau=0.02)`: Computes exact superlevel breadth $`A_\tau(\mathbf{p}) = \sum_i \mathbf{1}[p_i > \tau]`$ prior to token sampling.
   - `kloster_functional_power(probs, k=4)`: Evaluates exact sorted-knot layer-cake quadrature $`\mathcal{K}_\phi(\mathbf{p})`$ for $`\phi(u) = u^k`$ without $`\log()`$ tail singularities.
   - `laplacian_heat_volume(cluster_masses, tau=0.02)`: Computes active-subgraph semantic cluster volume $`V_{\tau,t}(\mathbf{p}; L)`$ across superlevel survivors.
   - `cluster_bandpass_kkt(cluster_logits, alpha=2.0, tau_max=0.20, lam=0.45)`: Solves the capped-Tsallis variational KKT conditions via 1D dual bisection on $`\mu^{\ast}`$, returning cluster probabilities $`P^{\ast}(\mathcal{C}_c)`$ with exact `0.00%` sub-floor tail leakage and per-cluster cap $`\tau_{\max}`$.
   - `kloster_jensen_disagreement(forecasts)`: Computes multi-model Brier variance decomposition $`D_K = \overline{M}_2 - M_2(\bar{\mathbf{p}})`$ and coherence ratio $`C_K`$ across an ensemble of model probability vectors.

3. **Symbolic proof and ablation runner ([`verify_proof_packet.py`](./verify_proof_packet.py)):**  
   Executes three verification stages in a single pass:
   - **Symbolic verification (`verify_sympy_theorems`):** Uses `sympy` to verify zero algebraic residual (`0`) across Theorem 1 (synonym-splitting token-cap collapse at $`S = 1/\tau_{\max}`$), Theorem 2 (cluster Vendi bound $`1/(k \tau_{\max}^2) = k`$), the sorted-knot layer-cake quadrature identity, and Theorem 4 ($`p^3 + 3p^2(1-p) - p = p(1-p)(2p-1)`$, confirming `0.700 -> 0.784` error amplification).
   - **300-round multi-agent ablation (`run_ablation`):** Simulates 24 semantic clusters $`\times`$ 8 surface paraphrases embedded in a $`10^5`$-token subword tail across all five regimes (`softmax_t10`, `softmax_t16`, `token_bandpass`, `cluster_bandpass`, and `bicameral_open`), asserting that the canonical trajectory JSON matches `SHA-384` digest `8b1b982a995df1f2fb53564e5daddd9252a5aeb147f44c33d3e0b3b6ad0f0c79d0f5592a96240e33700c0985da756eac`.
   - **Optional live white-box probe (`optional_local_whitebox_probe`):** Automatically falls back to deterministic offline mode if no local LLM server is active, or probes `http://127.0.0.1:8088/v1/chat/completions` (`top_logprobs=16`) when a local OpenAI-compatible white-box server is running.

4. **Precomputed evidence ([`evidence/benchmark_ablation.json`](./evidence/benchmark_ablation.json) and [`evidence/SHA384SUMS`](./evidence/SHA384SUMS)):**  
   Stores the full round-by-round metrics (`r = 1, 25, 50, 100, 150, 200, 250, 300`), stopping rounds, token-saving percentages, SymPy proof residuals, and cryptographic file hashes.

### Minimal Python usage

```python
from src.cluster_bandpass_kkt import (
    accessible_volume,
    cluster_bandpass_kkt,
    kloster_jensen_disagreement,
    laplacian_heat_volume,
)

# Aggregate log-sum-exp evidence across 6 semantic equivalence classes
cluster_logits = [3.4, 3.1, 2.5, 2.2, 1.9, -4.0]

# Solve capped-Tsallis bandpass allocation (alpha=2.0, max 0.20 per meaning cluster)
p_star = cluster_bandpass_kkt(cluster_logits, alpha=2.0, tau_max=0.20)
print([round(p, 4) for p in p_star])
# -> [0.2, 0.2, 0.2, 0.2, 0.2, 0.0]  (5 active clusters, 0.0% tail leak)

print("Active clusters A_0.02:", accessible_volume(p_star, tau=0.02))
print("Heat-trace volume:", round(laplacian_heat_volume(p_star, tau=0.02), 3))

# Compare homogeneous clone forecasts vs. cross-family forecasts
d_clones, _ = kloster_jensen_disagreement([p_star, p_star, p_star])
d_cross, _ = kloster_jensen_disagreement([p_star, [0.05, 0.15, 0.25, 0.25, 0.15, 0.15]])
print(f"Clone disagreement: {d_clones:.4f} | Cross-family disagreement: {d_cross:.4f}")
```

---

## Code & Data Availability (Reproducing the Study)

Only Python 3.9+ and `sympy` (`pip install sympy`) are required; no GPUs or paid API keys are needed.

```bash
git clone https://github.com/Nicholas-Michael-Kloster/multi-llm-semantic-collapse.git
cd multi-llm-semantic-collapse
python3 verify_proof_packet.py
sha384sum -c evidence/SHA384SUMS
```

Expected output:

```text
[PASS] 4/4 SymPy zero-residual proofs verified (Theorems 1-4 + knot identity).
[PASS] 5-regime 300-round ablation verified (SHA-384: 8b1b982a995df1f2fb53564e...).
[PASS] Cluster Bandpass Vendi = 5.855 (>= 5.0 floor, 0.0% tail leak).
paper/paper.tex: OK
src/cluster_bandpass_kkt.py: OK
evidence/benchmark_ablation.json: OK
```

---

## References

1. Kong, W., Lai, S., Piao, J. & Evans, J. Multi-large language model systems exhibit robust semantic collapse. *Nat. Mach. Intell.* **8**, 1901-1911 (2026). https://doi.org/10.1038/s42256-026-01345-2
2. Kong, W., Lai, S., Piao, J. & Evans, J. Multi-LLM systems exhibit robust semantic collapse. Preprint at https://arxiv.org/abs/2605.17193 (2026).
3. Huang, X., Chen, J., Fei, Y., Li, Z., Schwaller, P. & Ceder, G. Cumulative agentic skill creation through autonomous development and evolution. *Nat. Mach. Intell.* **8**, 1912-1926 (2026). https://doi.org/10.1038/s42256-026-01350-5
4. Kloster, N. M. *The Significance of Accessible Volume: A Way to Observe the Shape of a Model's Next Decision Before It Happens*. Technical Report (Nuclide Research, 2026). [GitHub](https://github.com/Nicholas-Michael-Kloster/research-papers/tree/main/accessible_volume_significance)
5. Kloster, N. M. *Beyond Neural Scaling Limits and Runtime Shannon Entropy: Accessible Volume, Operational Metacognition, and Decoupled Closed-Loop Control*. Technical Report (Nuclide Research, 2026). [GitHub](https://github.com/Nicholas-Michael-Kloster/research-papers/tree/main/beyond_open_loop_scaling)
6. Kloster, N. M. *Mathematical Foundations of Fuzzy-Trace Interpretability and Bicameral Grey-Box Control: Resolving NISTIR 8367's Open Problems via Accessible Volume and Operational Metacognition*. Technical Report (Nuclide Research, 2026). [GitHub](https://github.com/Nicholas-Michael-Kloster/research-papers/tree/main/fuzzy_trace_operational_metacognition)
7. Kloster, N. M. *Kloster Information Geometry, Dynamic Multi-Horizon Phase Transitions, and Partial-Observability Causal Identifiability*. Technical Report (Nuclide Research, 2026). [GitHub](https://github.com/Nicholas-Michael-Kloster/research-papers/tree/main/kloster_information_geometry)
8. Kloster, N. M. *Decoupled Accessible Volume and Bandpass Variational Slating for Calibrated Recommendation Feeds*. Technical Report (Nuclide Research, 2026). [GitHub](https://github.com/Nicholas-Michael-Kloster/research-papers/tree/main/accessible_volume_bandpass_slating)

---

## Citation

```bibtex
@techreport{kloster2026semantic_collapse,
  title       = {Resolving Multi-LLM Semantic Collapse and Hardening Self-Evolving Skill Agents via Cluster-Quotiented Bandpass Control and Bicameral Operational Metacognition},
  author      = {Kloster, Nicholas Michael},
  institution = {Nuclide Research},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/Nicholas-Michael-Kloster/multi-llm-semantic-collapse}
}
```

## License

Source code and verification scripts are released under the MIT License. The manuscript and figures are released under Creative Commons Attribution 4.0 International (CC-BY-4.0). See [`LICENSE`](./LICENSE) for full terms.
