# PRMPNN Architecture

PRMPNN couples frozen **ProteinMPNN** and **RNA-MPNN** through two asymmetric physical interaction adapters (**143,432** trainable parameters total: `127,526` protein + `15,906` RNA). Capacity is allocated in proportion to each polymer's physical complexity: the 20-letter rotameric protein adapter carries cross-chain $SE(3)$ pose attention and across-candidate competition, while the 4-letter rigid-base RNA adapter retains a compact, strongly regularized physical core. Model inputs consist exclusively of bare backbone coordinates—protein $\{\mathrm{N}, \mathrm{C}_\alpha, \mathrm{C}, \mathrm{O}\}$ plus analytically reconstructed $\mathrm{C}_\beta^*$, and the `12` ribose–phosphate heavy atoms of RNA—with zero side-chain or nucleobase coordinates exposed.

---

## 1. Local Backbone Frames & Stem Pairing (`prmpnn/frames.py`)

For a complex with $N_P$ protein residues and $N_R$ RNA nucleotides:

1. **Protein frame $(\mathbf{o}_i^P, \mathbf{R}_i^P) \in \mathbb{R}^3 \times SO(3)$**:
   - Virtual $\mathrm{C}_\beta^*$ is reconstructed analytically from $\mathbf{b} = \mathrm{C}_\alpha - \mathrm{N}$ and $\mathbf{d} = \mathrm{C} - \mathrm{C}_\alpha$:
     $$\mathrm{C}_\beta^* = \mathrm{C}_\alpha - 0.58273431(\mathbf{b}\times\mathbf{d}) + 0.56802827\,\mathbf{b} - 0.54067466\,\mathbf{d}$$
   - Centered at $\mathbf{o}_i^P = \mathrm{C}_{\alpha,i}$, Gram–Schmidt orthonormalization of $(\mathrm{C}_i - \mathrm{C}_{\alpha,i})$ and $(\mathrm{N}_i - \mathrm{C}_{\alpha,i})$ defines $\mathbf{R}_i^P = [\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3]$, with side-chain launch vector $\mathbf{u}_i^{\mathrm{cb}} = \mathrm{norm}(\mathrm{C}_{\beta,i}^* - \mathrm{C}_{\alpha,i})$.

2. **RNA ribose frame $(\mathbf{o}_j^R, \mathbf{R}_j^R)$ & duplex stem geometry**:
   - Centered at $\mathbf{o}_j^R = \mathrm{C1'}_j$, $\mathbf{e}_1 = \mathrm{norm}(\mathrm{C1'}_j - \frac{1}{2}(\mathrm{O4'}_j + \mathrm{C2'}_j))$ points along the glycosidic bond toward base probe $\mathbf{p}_j^R = \mathbf{o}_j^R + 2.6\,\mathbf{e}_1$, orthogonalized against $(\mathrm{C2'}_j - \mathrm{O4'}_j)$.
   - Each nucleotide identifies its nearest non-local base-zone partner $j^*$ ($|j - j^*| \ge 3$ or distinct chain), yielding sequence-free duplex pairing weight and stem exposure:
     $$w_{\mathrm{pair}, j} = \sigma\!\big(2.2(5.7 - d_{jj^*})\big)\,\sigma\!\big(4.0(-\mathbf{e}_{1,j}^R \cdot \mathbf{e}_{1,j^*}^R - 0.12)\big), \qquad e_j^{\mathrm{stem}} = 1 - 0.72\,w_{\mathrm{pair}, j} \in [0.28, 1.0]$$

---

## 2. Conformer Placement & 24-Channel Physical Field (`prmpnn/conformers.py`, `prmpnn/physics.py`)

Standard heavy-atom templates are fitted once from training representatives ($20 \times 8$ protein rotamers; $4 \times 3$ planar RNA bases), where each atom carries $(q^{\mathrm{formal}}, q^{\mathrm{esp}}, d^{\mathrm{hb}}, a^{\mathrm{hb}}, \mathbb{I}_{\mathrm{arom}})$.

Active interface positions ($g_i^{\mathrm{iface}} > 0.05$) transform templates into local frames, $\mathbf{x}_{i,c,m,a} = \mathbf{o}_i + \mathbf{R}_i\boldsymbol{\xi}_{c,m,a}$. On protein, conformers are hard-discarded only below the covalent exclusion boundary ($< 2.12\,\text{\AA}$) while the $2.12$--$2.35\,\text{\AA}$ induced-fit margin is continuously scored (soft sterics); on RNA the rigid $< 2.35\,\text{\AA}$ clash filter is retained ($\mathcal{V}_{i,c}$). Two tensors are computed:

1. **Pocket Geometry $\mathbf{g}_i \in \mathbb{R}^{31}$**: 5-center radial basis functions ($\{3.0, 4.2, 5.6, 7.2, 9.0\}\,\text{\AA}$) and local frame direction cosines to the $K=12$ nearest partner backbone groups, plus $\{4.5, 6.5, 9.0\}\,\text{\AA}$ log-burial counts and $e_i^{\mathrm{stem}}$.
2. **Physical Interaction Tensor $\mathbf{Z}_{i,c,m} \in \mathbb{R}^{24}$**:
   - **Channels `0–8` (Partner bare backbone)**: Dispersion contact ($\sum e^{-d/4}$, normalized by $\sqrt{S_c}$ on protein), steric overlap $\sum\mathrm{ReLU}(2.35-d)^2$, screened Coulomb, short-range partial-charge dipole, directional H-bonds (donor$\to$acceptor and acceptor$\leftarrow$donor), polar mismatch clash, aromatic contact, and a polymer-specific structural channel (rotamer feasibility fraction on protein; multi-atom bidentate H-bond synergy on RNA).
   - **Channels `9–17` (Belief-weighted partner 3D cloud $\mathbf{q}^{\mathrm{partner}}$)**: Evaluates the same physical kernels against the top-4 probability-weighted, collision-free conformers of neighboring partner residues; channel `17` models $\Phi_{\mathrm{PO}_4}(\mathrm{C}_{\beta,i}^*) \cdot Q_{\mathrm{formal}}(c)$ on protein and sidechain-to-base bidentate H-bonding on RNA.
   - **Channels `18–23` (Stacking & context)**: Coplanar $\pi$–$\pi$ / Arg-guanidinium cation–$\pi$ ring alignment, partner belief certainty $1 - \overline{H}(\mathbf{q}^{\mathrm{partner}})/\log V_{\mathrm{partner}}$, interface gate $g_i^{\mathrm{iface}}$, certainty-weighted intra-RNA Watson–Crick / wobble compatibility (burial $\times$ relative volume on protein), pairing weight $w_{\mathrm{pair}}$, and radial orientation.

Both tensors are scaled by candidate-shared training RMS constants ($\boldsymbol{\sigma}_{\mathrm{geom}} \in \mathbb{R}^{1\times 31}$, $\boldsymbol{\sigma}_{\mathrm{feat}} \in \mathbb{R}^{1\times 24}$) without candidate-specific mean subtraction.

---

## 3. Asymmetric Adapters: Cross-Pose Attention & Value–Advantage (Dueling) Split (`prmpnn/modules.py`)

### 3a. Protein adapter (`127,526` parameters)

| Component | Operation | Parameters |
|---|---|---:|
| `ConformerPool` | Temperature-scaled conformer attention (width 48) | `1,250` |
| `CrossPoseAttention` | 4-headed cross-chain $SE(3)$ pose attention: queries $\mathrm{LN}(\mathbf{h}_i^{(0)})\in\mathbb{R}^{128}\to 64$; keys/values from $[\mathrm{LN}(\mathbf{h}_k^{\mathrm{partner}});\, \mathbf{q}_k^{\mathrm{partner}}(4);\, \mathrm{pose}(23)]\in\mathbb{R}^{155}$ over the $K=12$ nearest partner backbone groups, with learned pose-bias on attention logits | `49,796` |
| `Shared Trunk` | Widened candidate MLP ($\mathbb{R}^{147}\to 96\to 64$, SiLU) fusing physical features with the 64-dim pose context | `20,416` |
| `CandidateCompetition` | Across-candidate 4-headed self-attention + FFN at the same site | `21,056` |
| `Prior Node Proj` | Trainable projection of a frozen node ($\mathrm{LN}(\mathbf{h}_i^{(0)})\in\mathbb{R}^{128}\to\mathbb{R}^{32}$) | `4,128` |
| `Site Shift Head` | Zero-initialized linear head ($\mathbb{R}^{224}\to\mathbb{R}^{128}$) | `28,800` |
| `Logit Proj` | Candidate contrast projection | `2,048` |
| `Candidate Head` | Zero-initialized contrast head (no bias) | `32` |
| **Protein Total** | | **`127,526`** |

The 23-dimensional relative-pose features combine frame-direction cosines and the relative rotation matrix $\mathbf{R}_i^{\top}\mathbf{R}_k$, making every attention logit exactly $SE(3)$-invariant (verified by automated rotation/translation tests).

### 3b. RNA adapter (`15,906` parameters, compact physical core)

| Component | Operation | Parameters |
|---|---|---:|
| `ConformerPool` | Temperature-scaled conformer attention ($\mathbb{R}^{24}\to 24\to 1 + \tau$) | `626` |
| `Shared Trunk` | Candidate MLP ($\mathbb{R}^{83}\to 24\to 32$, SiLU) | `2,816` |
| `Prior Node Proj` | Trainable projection of a frozen node ($\mathbb{R}^{128}\to\mathbb{R}^{16}$) | `2,064` |
| `Site Shift Head` | Zero-initialized linear head ($\mathbb{R}^{80}\to\mathbb{R}^{128}$) | `10,368` |
| `Candidate Head` | Zero-initialized contrast head (no bias) | `32` |
| **RNA Total** | | **`15,906`** |
| **Bilateral Total** | | **`143,432`** |

Given pooled candidate features $\overline{\mathbf{z}}_{i,c}$ and prior summary $\mathbf{c}_{i,c}^{\mathrm{prior}} \in \mathbb{R}^4$, each trunk produces $\mathbf{u}_{i,c}$, which splits into:
- **Site Context Shift ($\Delta\mathbf{h}_i \in \mathbb{R}^{128}$)**:
  $$\overline{\mathbf{u}}_i = \begin{cases} \big[\sum_c q_{i,c}\mathbf{u}_{i,c}\;;\; \bar{\mathbf{u}}_i\;;\; \mathbf{c}_i^{\mathrm{pose}}\;;\; W_{\mathrm{node}}\mathrm{LN}(\mathbf{h}_i^{(0)})\big] \in \mathbb{R}^{224} & \text{(protein)}\\[4pt] \big[\sum_c q_{i,c}\mathbf{u}_{i,c}\;;\; \bar{\mathbf{u}}_i\;;\; W_{\mathrm{node}}\mathrm{LN}(\mathbf{h}_i^{(0)})\big] \in \mathbb{R}^{80} & \text{(RNA)} \end{cases}, \qquad \Delta\mathbf{h}_i = m_i^{(h)} c_i \tanh\!\left(\frac{W_h\overline{\mathbf{u}}_i}{c_i}\right), \quad c_i = r_h\frac{\lVert\mathbf{h}_i^{(0)}\rVert_2}{\sqrt{128}}$$
  ($r_h = 0.34$ protein, $0.16$ RNA), added to $\mathbf{h}_i^{(0)}$ before the frozen 3-layer GNN decoder.
- **Zero-Mean Candidate Fit ($\Delta\boldsymbol{\ell}_{i,c} \in \mathbb{R}$)**:
  Let $r$ be the output of the scalar head. Protein projects centered candidate states to 32 dimensions, applies SiLU and centers again. RNA uses the centered trunk states directly. With $z_{i,c}=b_\ell\tanh(r_{i,c}/b_\ell)$, the correction is $m_i^{(\ell)}(z_{i,c}-\bar z_i)$. Centered elements can exceed the pre-centering scale.
  ($b_\ell = 2.40$ protein, $1.45$ RNA), attenuated where the frozen prior is already confident ($p_0 = 0.80$ protein, $0.66$ RNA) and scaled by $e_j^{\mathrm{stem}}$ on RNA stems.

Both output heads start at zero. Protein also reads frozen partner states through pose attention. RNA uses a compact representation with nine padding channels in the geometry vector.

---

## 4. Two-Level Reciprocal Belief Exchange & Causal Training (`prmpnn/inference.py`, `training/trainer.py`)

1. **Stage I — Pre-Commitment Soft Cloud Exchange (`rounds = 2`)**:
   - Initialization updates protein using both prior beliefs, then RNA using the new protein belief. Fixed positions are pinned to one-hot identities.
   - Over $R = 2$ synchronous rounds, both chains exchange soft probability clouds with annealed temperature $\tau_r = 1 + 0.2(R-r)/R$ and damping $\alpha = 0.65$:
     $$\mathbf{q}_{\mathrm{side}}^{(r)} = (1 - \alpha)\,\mathbf{q}_{\mathrm{side}}^{(r-1)} + \alpha\,\mathrm{softmax}\!\left(\frac{\boldsymbol{\ell}_{\mathrm{prior}}(\Delta\mathbf{h}^{(r)}) + \Delta\boldsymbol{\ell}^{(r)}}{\tau_r}\right)$$
2. **Stage II — Step-by-Step Causal Design with Local Polish (`site_steps = 2`)**:
   - Decoding proceeds along any causal order: earlier sites are pinned to committed one-hot letters, future sites retain $\mathbf{q}^{(2)}$, and each active site runs $K = 2$ damped fixed-point updates before sampling.
3. **Training** detaches beliefs between global rounds. A training prefix normally uses the current argmax. In 20% of examples, prefix tokens use native identities with probability 0.8 and prior samples otherwise. Only earlier ranks and fixed positions are visible. Losses cover margin, prior preservation, cascade KL, update magnitude and round-wise changes.
