# PRMPNN Mathematical & Algorithmic Architecture

PRMPNN is a bilateral inverse-folding adapter for protein–RNA complexes built on frozen single-polymer priors (`ProteinMPNN` and `RNA-MPNN`). It operates strictly on **identity-neutral backbone coordinates** — never observing native side-chain or nucleobase ring atoms — and couples both polymers through a **unified conformer-physics representation with Dueling readouts** and **two-level reciprocal belief iteration**.

Total trainable parameters: **31,812** (`15,906` protein branch + `15,906` RNA branch), initialized such that initial predictions are bit-identical to the frozen single-molecule priors.

---

## 1. Identity-Neutral Input Contract & Rigid Local Frames (`prmpnn/frames.py`)

Given a protein–RNA complex backbone with $N_P$ protein residues and $N_R$ RNA nucleotides:

1. **Protein neutral backbone ($5$ sites per residue)**:
   - Observed main-chain heavy atoms $\{\mathrm{N}, \mathrm{C}_\alpha, \mathrm{C}, \mathrm{O}\}$ plus analytically reconstructed virtual $\mathrm{C}_\beta^*$:
     $$\mathbf{b} = \mathrm{C}_\alpha - \mathrm{N}, \quad \mathbf{d} = \mathrm{C} - \mathrm{C}_\alpha, \quad \mathbf{a} = \mathbf{b} \times \mathbf{d}$$
     $$\mathrm{C}_\beta^* = \mathrm{C}_\alpha - 0.58273431\,\mathbf{a} + 0.56802827\,\mathbf{b} - 0.54067466\,\mathbf{d}$$
   - Orthonormal right-handed residue frame $(\mathbf{o}_i^P, \mathbf{R}_i^P) \in \mathbb{R}^3 \times SO(3)$ centered at $\mathbf{o}_i^P = \mathrm{C}_{\alpha, i}$:
     $$\mathbf{e}_1 = \mathrm{norm}(\mathrm{C}_i - \mathrm{C}_{\alpha,i}), \quad \mathbf{e}_2 = \mathrm{norm}\big((\mathrm{N}_i - \mathrm{C}_{\alpha,i}) - ((\mathrm{N}_i - \mathrm{C}_{\alpha,i})\cdot\mathbf{e}_1)\mathbf{e}_1\big), \quad \mathbf{e}_3 = \mathbf{e}_1 \times \mathbf{e}_2$$
   - Unit side-chain launch axis: $\mathbf{u}_i^{\mathrm{cb}} = \mathrm{norm}(\mathrm{C}_{\beta,i}^* - \mathrm{C}_{\alpha,i})$.

2. **RNA neutral sugar–phosphate backbone ($12$ heavy atoms per nucleotide)**:
   - Observed backbone atoms $\{\mathrm{P}, \mathrm{OP1}, \mathrm{OP2}, \mathrm{O5'}, \mathrm{C5'}, \mathrm{C4'}, \mathrm{O4'}, \mathrm{C3'}, \mathrm{O3'}, \mathrm{C2'}, \mathrm{O2'}, \mathrm{C1'}\}$ (zero nucleobase atoms).
   - Orthonormal ribose sugar frame $(\mathbf{o}_j^R, \mathbf{R}_j^R)$ centered at glycosidic carbon $\mathbf{o}_j^R = \mathrm{C1'}_j$:
     $$\mathbf{e}_1 = \mathrm{norm}\!\left(\mathrm{C1'}_j - \tfrac{1}{2}(\mathrm{O4'}_j + \mathrm{C2'}_j)\right), \quad \mathbf{e}_2 = \mathrm{norm}\big((\mathrm{C2'}_j - \mathrm{O4'}_j)_\perp\big), \quad \mathbf{e}_3 = \mathbf{e}_1 \times \mathbf{e}_2$$
     (falling back to $(\mathrm{C1'}, \mathrm{C4'}, \mathrm{P})$ if $\mathrm{O4'}$ or $\mathrm{C2'}$ is absent), where $\mathbf{e}_1$ points along the glycosidic bond into the nucleobase zone $\mathbf{p}_j^R = \mathbf{o}_j^R + 2.6\,\mathbf{e}_{1,j}^R$.
   - **Sequence-free intra-RNA stem pairing & exposure**: For each nucleotide $j$, the nearest non-local nucleotide $j^*$ ($|j - j^*| \ge 3$ or distinct chain) in base-zone distance $d_{jj^*} = \lVert \mathbf{p}_j^R - \mathbf{p}_{j^*}^R \rVert_2$ receives geometric pairing weight and stem exposure factor:
     $$w_{\mathrm{pair}, j} = \sigma\!\big(2.2(5.7 - d_{jj^*})\big)\,\sigma\!\big(4.0(-\mathbf{e}_{1,j}^R \cdot \mathbf{e}_{1,j^*}^R - 0.12)\big) \in [0, 1], \qquad e_j^{\mathrm{stem}} = 1 - 0.72\,w_{\mathrm{pair}, j} \in [0.28, 1.0]$$

---

## 2. Multi-Conformer Placement & Unified Physical–Geometric Field (`prmpnn/conformers.py`, `prmpnn/physics.py`)

A deterministic medoid conformer library is extracted once from training representatives:
- Protein: $V_P = 20$ amino acids $\times$ $M_P = 8$ side-chain rotamers ($\boldsymbol{\xi}_{c,m,a}^P \in \mathbb{R}^3$).
- RNA: $V_R = 4$ bases $\times$ $M_R = 3$ planar base conformers ($\boldsymbol{\xi}_{c,m,a}^R \in \mathbb{R}^3$).
- Each heavy atom carries a 5-tuple of physical constants $(q^{\mathrm{formal}}, q^{\mathrm{esp}}, d^{\mathrm{hb}}, a^{\mathrm{hb}}, \mathbb{I}_{\mathrm{arom}})$.

For each position $i$, we identify the $K = 12$ nearest cross-molecular partner residues and compute an interface proximity envelope $g_i^{\mathrm{iface}} \in [0, 1]$ (for protein: smooth quadratic envelope over $d_{\min}(\mathrm{C}_{\beta,i}^*, \text{RNA backbone}) \in [4.2, 9.5]\,\text{\AA}$; for RNA: maximum of direct base-probe proximity $[3.0, 6.0]\,\text{\AA}$ and protein $\mathrm{C}_\alpha\to\mathrm{C}_\beta^*$ launch-cone reach). Positions with $g_i^{\mathrm{iface}} \le 0.05$ are inactive and bypass conformer expansion entirely.

On active interface positions, two tensors are evaluated without autograd overhead:

### 2.1 Sequence-Free Pocket Geometry $\mathbf{g}_i \in \mathbb{R}^{31}$
- Partner neutral-backbone functional groups (protein queries 3 RNA groups: phosphate $\{\mathrm{OP1, OP2, P}\}$, ribose $\{\mathrm{C4', O2', C1'}\}$, base-zone anchor $\mathbf{p}^R$; RNA queries 2 protein groups: mainchain polar $\{\mathrm{N, O}\}$ and $\mathrm{C}_\beta^*$, zero-padded to 3 groups):
  - 5 Gaussian radial basis functions at centers $\{3.0, 4.2, 5.6, 7.2, 9.0\}\,\text{\AA}$ ($\sigma = 1.1\,\text{\AA}$),
  - 4 exponentially distance-weighted unit direction projections $(\bar{\mathbf{u}}\cdot\mathbf{e}_1, \bar{\mathbf{u}}\cdot\mathbf{e}_2, \bar{\mathbf{u}}\cdot\mathbf{e}_3, \bar{\mathbf{u}}\cdot\mathbf{u}^{\mathrm{emit}})$.
- Plus 3 log-burial counts within $\{4.5, 6.5, 9.0\}\,\text{\AA}$ and exposure scalar $e_i^{\mathrm{stem}}$ ($3 \times 9 + 3 + 1 = 31$ dimensions), normalized by training RMS scale $\boldsymbol{\sigma}_{\mathrm{geom}} \in \mathbb{R}^{1 \times 31}$.

### 2.2 Candidate $\times$ Conformer Reciprocal Interaction Tensor $\mathbf{Z}_{i,c,m} \in \mathbb{R}^{24}$
Rigidly transforming template conformer $(c, m)$ into site $i$'s frame gives $\mathbf{x}_{i,c,m,a} = \mathbf{o}_i + \mathbf{R}_i\boldsymbol{\xi}_{c,m,a}$. Conformers with any heavy-atom steric overlap $< 2.35\,\text{\AA}$ against non-adjacent self backbone or partner neutral backbone are flagged invalid (`conformer_ok[i, c, m] = False`). Given current sequence belief distributions $(\mathbf{q}^P, \mathbf{q}^R)$ on both chains:

- **Channels `0–8` (Direct Partner Neutral-Backbone Physics, $9$ dims)**:
  1. Soft dispersion contact ($\sum e^{-d/4}$, normalized by $\sqrt{S_c}$ on protein to eliminate molecular-weight bias across Gly$\dots$Trp),
  2. Short-range steric clash $\sum \mathrm{ReLU}(2.35 - d)^2$,
  3. Screened formal-charge Coulomb $\sum \frac{q_c q_p}{d} e^{-d/4}$,
  4. Short-range partial-charge dipole $\sum q_c^{\mathrm{esp}} q_p^{\mathrm{esp}} e^{-((d-3.15)/0.75)^2}$,
  5. Directional H-bond (candidate donor $\to$ partner backbone acceptor) with covalent/ring-inplane orientation factor,
  6. Directional H-bond (candidate acceptor $\leftarrow$ partner backbone donor),
  7. Like-polarity donor–donor / acceptor–acceptor electrostatic clash,
  8. Aromatic contact (normalized by aromatic ring size on protein),
  9. Polymer-specific structural term: **multi-prong bidentate H-bond synergy** $\frac{1}{5}\mathrm{softplus}(5(\sum_a \tanh(2.2 h_a) - 1.05))$ on RNA; **collision-free rotamer feasibility fraction** $\frac{1}{M_P}\sum_m \mathbb{I}[\text{valid}_{i,c,m}]$ on protein.
- **Channels `9–17` (Belief-Weighted Expected Partner 3D Conformer Field, $9$ dims)**:
  - For the $K=12$ partner neighbors, top-4 highest-probability categories in $\mathbf{q}^{\mathrm{partner}}_k$ are renormalized and distributed uniformly across their collision-free conformers, forming a probabilistic 3D partner atom cloud.
  - Channels `9–16` evaluate the same 8 physical kernels against this dynamic belief-weighted partner cloud.
  - Channel `17`: **bidentate sidechain-to-base H-bond synergy** on RNA; **long-range Debye phosphate potential at $\mathrm{C}_\beta^*$ $\times$ amino-acid net formal charge** $\Phi_{\mathrm{PO}_4}(\mathrm{C}_{\beta,i}^*) \cdot Q_{\mathrm{formal}}(c)$ on protein ($Q_{\mathrm{formal}} \in \{+1, +0.4, 0, -1\}$), directly penalizing acidic $\mathrm{D/E}$ placement inside polyanionic RNA grooves while rewarding basic $\mathrm{K/R}$ salt bridges.
- **Channels `18–23` (Coplanar Stacking, Epistemic Certainty & Intra-Chain Context, $6$ dims)**:
  - `18`: Coplanar aromatic $\pi$–$\pi$ and Arg-guanidinium cation–$\pi$ ring-normal alignment $(\mathbf{n}_1\cdot\mathbf{n}_2)^2 \exp(-((|z_\perp|-3.45)/0.6)^2 - (r_\parallel/2.15)^2)$;
  - `19`: Partner sequence certainty $1 - \overline{H}(\mathbf{q}^{\mathrm{partner}}_{\mathcal{N}(i)}) / \log V_{\mathrm{partner}} \in [0, 1]$;
  - `20`: Interface proximity gate $g_i^{\mathrm{iface}}$;
  - `21`: Certainty-weighted intra-RNA Watson–Crick / $\mathrm{G\cdot U}$ wobble pairing compatibility $(\mathbf{q}^R_{j^*} M_{\mathrm{WC}}) w_{\mathrm{pair}, j} (1 - H(\mathbf{q}^R_{j^*})/\log 4)$ on RNA; burial $\times$ standardized candidate volume on protein;
  - `22`: Pairing geometry confidence $w_{\mathrm{pair}, j}$ (RNA) / $0$ (protein);
  - `23`: Frame radial orientation cosine.

Crucially, $\mathbf{Z}_{i,c,m}$ is scaled by a **candidate-shared** RMS vector $\boldsymbol{\sigma}_{\mathrm{feat}} \in \mathbb{R}^{1 \times 24}$ without subtracting candidate-specific means, preserving intrinsic physical differences across candidates while guaranteeing zero class-frequency bias.

---

## 3. Unified Conformer-Physics Trunk & Dueling Readouts (`prmpnn/modules.py`)

Both branches use the exact same `Adapter` module (`15,906` trainable parameters per polymer; `31,812` total):

| Submodule | Tensor Operation | Parameters (per side) |
|---|---|---:|
| `ConformerPool` | $\mathbb{R}^{24} \to 24 \to 1$ + learnable temperature $\tau$ | `626` |
| `Shared Trunk` | $\mathbb{R}^{83} \to 24 \to 32$ (SiLU) | `2,816` |
| `Prior Node Proj` | $\mathrm{LN}(\mathbf{h}_i^{(0)}) \in \mathbb{R}^{128} \to \mathbb{R}^{16}$ | `2,064` |
| `Dueling Node Head` | $\mathbb{R}^{80} \to \mathbb{R}^{128}$ (zero-initialized) | `10,368` |
| `Dueling Logit Head` | $\mathbb{R}^{32} \to \mathbb{R}^{1}$ (zero-initialized, no bias) | `32` |
| **Subtotal per polymer** | | **`15,906`** |
| **Bilateral Total (Protein + RNA)** | | **`31,812`** |

### Forward Equations at Active Interface Site $i$:
1. **Conformer Pooling**:
   $$\alpha_{i,c,m} = \mathrm{softmax}_{m \in \mathcal{V}_{i,c}}\!\left(\frac{s_\theta(\tilde{\mathbf{Z}}_{i,c,m})}{\mathrm{softplus}(\tau) + 0.2}\right), \qquad \overline{\mathbf{z}}_{i,c} = \begin{cases} \frac{1}{2}\sum_m \alpha_{i,c,m}\tilde{\mathbf{Z}}_{i,c,m} + \frac{1}{2}\max_{m \in \mathcal{V}_{i,c}} \tilde{\mathbf{Z}}_{i,c,m}, & \text{protein} \\ \sum_m \alpha_{i,c,m}\tilde{\mathbf{Z}}_{i,c,m}, & \text{RNA} \end{cases}$$
2. **Unified Candidate State Representation $\mathbf{u}_{i,c} \in \mathbb{R}^{32}$**:
   $$\mathbf{u}_{i,c} = \phi_\theta\!\left(\Big[\overline{\mathbf{z}}_{i,c}\;;\; \overline{\mathbf{z}}_{i,c} - \tfrac{1}{V}\textstyle\sum_{c'} \overline{\mathbf{z}}_{i,c'}\;;\; \mathbf{c}^{\mathrm{prior}}_{i,c}\;;\; \tilde{\mathbf{g}}_i\Big]\right) \in \mathbb{R}^{32}$$
   where $\mathbf{c}^{\mathrm{prior}}_{i,c} = [q_{i,c},\; \tfrac{1}{4}\log p_{i,c}^{\mathrm{prior}},\; \tfrac{1}{4}(\ell_{i,c}^{\mathrm{prior}} - \max_{c'}\ell_{i,c'}^{\mathrm{prior}}),\; H(\mathbf{p}_i^{\mathrm{prior}})/\log V] \in \mathbb{R}^4$.
3. **Dueling Decomposition (State Value $\Delta\mathbf{h}_i$ + Zero-Mean Candidate Advantage $\Delta\boldsymbol{\ell}_{i,c}$)**:
   - **Node-State Shift $\Delta\mathbf{h}_i \in \mathbb{R}^{128}$** (aggregates site-level expected interface state and injects into frozen encoder node representation $\mathbf{h}_i^{(0)} + \Delta\mathbf{h}_i$ so intra-chain GNN layers propagate groove awareness to neighboring residues):
     $$\overline{\mathbf{u}}_i = \Big[\textstyle\sum_{c=1}^V q_{i,c}\mathbf{u}_{i,c}\;;\; \tfrac{1}{V}\sum_{c=1}^V \mathbf{u}_{i,c}\;;\; W_{\mathrm{node}}\mathrm{LN}(\mathbf{h}_i^{(0)})\Big] \in \mathbb{R}^{80}$$
     $$\Delta\mathbf{h}_i = m_i^{(h)} \cdot c_i \tanh\!\left(\frac{W_h \overline{\mathbf{u}}_i}{c_i}\right), \qquad c_i = r_h \frac{\lVert\mathbf{h}_i^{(0)}\rVert_2}{\sqrt{128}}$$
     ($r_h = 0.28$ protein, $0.16$ RNA).
   - **Candidate Logit Contrast $\Delta\boldsymbol{\ell}_{i,c} \in \mathbb{R}$** (scores candidate-specific 3D physical fit relative to competing candidates at the same position):
     $$r_{i,c} = \mathbf{w}_\ell^\top \!\left(\mathbf{u}_{i,c} - \frac{1}{V}\sum_{c'=1}^V \mathbf{u}_{i,c'}\right), \qquad \Delta\boldsymbol{\ell}_{i,c} = m_i^{(\ell)} \cdot b_\ell \tanh\!\left(\frac{r_{i,c} - \bar{r}_i}{b_\ell}\right)$$
     ($b_\ell = 2.00$ protein, $1.45$ RNA), where $m_i^{(\ell)} = g_i^{\mathrm{iface}} \cdot e_i^{\mathrm{stem}} \cdot \mathrm{clamp}\big(1 - s\,\mathrm{ReLU}(\frac{p_{\max, i} - p_0}{1 - p_0})^2,\; 1-s,\; 1\big)$ shields positions where the frozen single-chain prior is already highly confident ($(p_0, s) = (0.80, 0.45)$ protein; $(0.66, 0.72)$ RNA, plus short-oligo damping $\mathrm{clamp}(N_{\mathrm{des}}^R / 12, 0.35, 1.0)$).

---

## 4. Two-Level Reciprocal Iteration & Exact Causal Training (`prmpnn/inference.py`, `training/trainer.py`)

### Stage I: Global Damped Soft Mean-Field Iteration (`rounds = 2`)
Before any discrete sequence token is irreversibly committed:
1. **Initialization ($r = 0$)**: Starting from unadapted frozen-prior marginals $(\mathbf{q}_P^{\mathrm{init}}, \mathbf{q}_R^{\mathrm{init}})$ (with fixed context residues pinned to exact one-hot vectors), protein updates first against the neutral RNA sugar–phosphate field to yield $\mathbf{q}_P^{(0)}$ (immediately eliminating ProteinMPNN's acidic groove hallucination), and RNA updates against $(\mathbf{q}_P^{(0)}, \mathbf{q}_R^{\mathrm{init}})$ to yield $\mathbf{q}_R^{(0)}$.
2. **Reciprocal Soft-Field Rounds ($r = 1 \dots R$, $R = 2$)**: Both chains synchronously recompute $(\Delta\mathbf{h}^{(r)}, \Delta\boldsymbol{\ell}^{(r)})$ from the previous round's detached partner beliefs $(\mathbf{q}_P^{(r-1)}, \mathbf{q}_R^{(r-1)})$, run the frozen 3-layer GNN decoders with $\mathbf{h}^{(0)} + \Delta\mathbf{h}^{(r)}$, and apply annealed damped belief updates ($\tau_r = 1 + 0.2\frac{R-r}{R}$, $\alpha = 0.65$):
   $$\mathbf{q}_{\mathrm{side}}^{(r)} = (1 - \alpha)\,\mathbf{q}_{\mathrm{side}}^{(r-1)} + \alpha\,\mathrm{softmax}\!\left(\frac{\boldsymbol{\ell}_{\mathrm{prior}}(\Delta\mathbf{h}^{(r)}) + \Delta\boldsymbol{\ell}^{(r)}}{\tau_r}\right)$$
   *(Uncommitted design positions always traverse the frozen MPNN's sequence-free `forward` edge branch, strictly respecting the prior's acyclic causal training contract and avoiding cyclic label echo.)*

### Stage II: Causal Autoregressive Decoding with Local Self-Consistency (`site_steps = 2`)
Given the converged global state $(\Delta\mathbf{h}^{(R)}, \mathbf{q}^{(R)})$, positions are decoded along the task's causal order. At rank $t$ (decoding site $i$ on `side`):
- All positions with rank $< t$ are pinned to their committed discrete one-hot tokens; uncommitted positions $> t$ retain their Stage-I converged soft beliefs $\mathbf{q}^{(R)}$.
- Site $i$ executes $K = 2$ local self-consistent fixed-point steps: updating its local query posterior $\mathbf{q}_i^{(k)}$, re-evaluating $(\Delta\mathbf{h}_i^{(k)}, \Delta\boldsymbol{\ell}_i^{(k)})$ and its exact causal-prefix frozen-decoder readout $\boldsymbol{\ell}^{\mathrm{prior}}_i(\Delta\mathbf{h}_i^{(k)})$, and committing $s_i \sim \mathrm{Cat}(\mathrm{softmax}(\boldsymbol{\ell}_i^{(K)} / T))$ (or $\arg\max$ at $T = 0$).

### Aligned Unrolled Training Objective (`training/losses.py`)
Training unrolls the exact same $R = 2$ global rounds plus batched rank-exact causal prefix queries (`forward_exact_prefixes_differentiable` + `batch_site_logits` with $K = 2$ local steps), optimizing:
$$\mathcal{L} = \mathcal{L}_{\mathrm{prefix}} + 0.65 \sum_{r=0}^R w_r \Big(\mathcal{L}_{\mathrm{round}}^{(r)} + 0.20\,\mathrm{ReLU}\big(\log \pi^{(r-1)}(y) - \log \pi^{(r)}(y)\big)\Big)$$
where each supervised term combines:
1. **Softplus native-vs-competitor margin loss** on active interface sites (upweighted $1.4\times$ when the prior is already correct),
2. **Prior-preservation KL divergence** ($0.55\,\mathrm{KL}(\pi \Vert \pi_{\mathrm{prior}})$) normalized over prior-correct interface positions,
3. **Non-interface silence KL divergence** ($1.10\,\mathrm{KL}(\pi \Vert \pi_{\mathrm{prior}})$) normalized over non-interface positions, and
4. **Bounded logit L2 regularization** ($0.01\lVert\boldsymbol{\ell} - \boldsymbol{\ell}_{\mathrm{prior}}\rVert_2^2$).
