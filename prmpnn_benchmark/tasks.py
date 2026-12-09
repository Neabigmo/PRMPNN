from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch


TASK_TYPES = {"protein_only", "rna_only", "joint"}
PARTNER_CONDITIONS = {"geometry_only", "known_partner", "partial_partner"}
# Rich fixed-partner atoms are not represented by the current graph features.
# Fail closed rather than accepting a policy name that changes only metadata.
ATOM_POLICIES = {"safe_only"}
MASK_MODES = {"global", "contiguous", "scattered", "interface_region", "interface_block",
              "shell_completion", "mixed"}
DECODE_POLICIES = {"protein_first", "rna_first", "joint_random", "alternating",
                   "interface_first", "protein_first_reverse", "rna_first_reverse",
                   "alternating_reverse"}


class UndefinedEvaluationTask(ValueError):
    """A protocol entry that is undefined for one particular complex.

    This is distinct from an implementation error.  For example, an
    interface-block task for a complex with no audited interface residues on
    its active side has no valid design mask and must be recorded as skipped,
    not coerced into a different task and not allowed to abort a Val matrix.
    """


@dataclass(frozen=True)
class TaskSpec:
    task_type: str
    partner_condition: str
    atom_policy: str
    mask_mode: str
    decode_policy: str

    def __post_init__(self) -> None:
        if self.task_type not in TASK_TYPES:
            raise ValueError(f"invalid task_type: {self.task_type}")
        if self.partner_condition not in PARTNER_CONDITIONS:
            raise ValueError(f"invalid partner_condition: {self.partner_condition}")
        if self.atom_policy not in ATOM_POLICIES:
            raise ValueError(f"invalid atom_policy: {self.atom_policy}")
        if self.mask_mode not in MASK_MODES:
            raise ValueError(f"invalid mask_mode: {self.mask_mode}")
        if self.decode_policy not in DECODE_POLICIES:
            raise ValueError(f"invalid decode_policy: {self.decode_policy}")
        # Joint training deliberately spans 0%, partial and 100% known
        # partner states.  The task remains joint because both polymers are
        # decoded; partner_condition controls only the information state.
        if self.task_type != "joint" and self.partner_condition == "partial_partner":
            raise ValueError("partial_partner is reserved for joint tasks")
        if self.decode_policy.startswith("alternating") and self.task_type != "joint":
            raise ValueError("alternating decoding requires a joint task")


def stable_seed(*parts: object) -> int:
    raw = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**63 - 1)


def _nonempty_mask(n: int, mode: str, generator: torch.Generator,
                   chain_labels: torch.Tensor | None = None) -> torch.Tensor:
    if n <= 0:
        return torch.zeros(0, dtype=torch.bool)
    if mode == "global":
        return torch.ones(n, dtype=torch.bool)
    if mode == "contiguous":
        length = max(1, n // 10)
        out = torch.zeros(n, dtype=torch.bool)
        if chain_labels is None:
            start = int(torch.randint(n - length + 1, (1,), generator=generator))
            out[start:start + length] = True
            return out
        labels = torch.as_tensor(chain_labels).cpu()
        if labels.shape != (n,):
            raise ValueError("chain labels must match sequence length")
        # Pick a chain through a uniformly sampled residue, then keep the
        # segment inside that chain. Concatenated chains must not create an
        # artificial cross-chain local-design interval.
        anchor = int(torch.randint(n, (1,), generator=generator))
        positions = torch.where(labels == labels[anchor])[0]
        span = min(length, len(positions))
        start = int(torch.randint(len(positions) - span + 1, (1,), generator=generator))
        out[positions[start:start + span]] = True
        return out
    if mode in {"scattered", "mixed"}:
        out = torch.rand(n, generator=generator) < 0.5
        if not out.any():
            out[int(torch.randint(n, (1,), generator=generator))] = True
        return out
    raise ValueError(mode)


def _interface_block_mask(interface: torch.Tensor,
                          chain_labels: torch.Tensor | None,
                          generator: torch.Generator) -> torch.Tensor:
    """Select one short, chain-local sequence block around an interface seed.

    ``interface_region`` means the complete audited safe-geometry region.
    ``interface_block`` is deliberately different: it is a contiguous local
    completion problem, and therefore cannot be the scattered interface mask
    itself.  The block length is ten percent of the selected chain (at least
    one residue), and its center is sampled from that chain's interface seeds.
    """
    interface = torch.as_tensor(interface, dtype=torch.bool).cpu()
    n = len(interface)
    if not interface.any():
        return torch.zeros_like(interface)
    if chain_labels is None:
        labels = torch.zeros(n, dtype=torch.long)
    else:
        labels = torch.as_tensor(chain_labels).cpu()
        if labels.shape != (n,):
            raise ValueError("chain labels must match interface mask length")
    chains = torch.unique(labels[interface])
    chain = chains[int(torch.randint(len(chains), (1,), generator=generator))]
    positions = torch.where(labels == chain)[0]
    seeds = positions[interface[positions]]
    center = int(seeds[int(torch.randint(len(seeds), (1,), generator=generator))])
    length = max(1, int(round(0.10 * len(positions))))
    length = min(length, len(positions))
    offset = length // 2
    start = max(int(positions[0]), min(center - offset,
                                      int(positions[-1]) - length + 1))
    selected = torch.zeros_like(interface)
    selected[start:start + length] = labels[start:start + length] == chain
    return selected


def make_design_masks(n_protein: int, n_rna: int, task_type: str,
                      mask_mode: str, seed: int,
                      protein_chain_labels: torch.Tensor | None = None,
                      rna_chain_labels: torch.Tensor | None = None,
                      protein_interface_mask: torch.Tensor | None = None,
                      rna_interface_mask: torch.Tensor | None = None,
                      protein_shell: torch.Tensor | None = None,
                      rna_shell: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if task_type not in TASK_TYPES or mask_mode not in MASK_MODES:
        raise ValueError("invalid task or mask mode")
    generator = torch.Generator().manual_seed(seed)
    if mask_mode in {"interface_region", "interface_block"}:
        if protein_interface_mask is None or rna_interface_mask is None:
            raise ValueError("interface_region requires audited interface masks")
        p_interface = torch.as_tensor(protein_interface_mask, dtype=torch.bool).cpu().clone()
        r_interface = torch.as_tensor(rna_interface_mask, dtype=torch.bool).cpu().clone()
        if mask_mode == "interface_region":
            p, r = p_interface, r_interface
        else:
            p = _interface_block_mask(p_interface, protein_chain_labels, generator)
            r = _interface_block_mask(r_interface, rna_chain_labels, generator)
        if p.shape != (n_protein,) or r.shape != (n_rna,):
            raise ValueError("interface mask shape mismatch")
    elif mask_mode == "shell_completion":
        if protein_shell is None or rna_shell is None:
            raise ValueError("shell_completion requires graph-distance shell labels")
        ps = torch.as_tensor(protein_shell).cpu()
        rs = torch.as_tensor(rna_shell).cpu()
        if ps.shape != (n_protein,) or rs.shape != (n_rna,):
            raise ValueError("shell label shape mismatch")
        def select(shell: torch.Tensor) -> torch.Tensor:
            available = torch.unique(shell[shell > 0])
            if not len(available):
                return torch.zeros_like(shell, dtype=torch.bool)
            chosen = available[int(torch.randint(len(available), (1,), generator=generator))]
            return shell == chosen
        p, r = select(ps), select(rs)
    else:
        p = _nonempty_mask(n_protein, mask_mode, generator, protein_chain_labels)
        r = _nonempty_mask(n_rna, mask_mode, generator, rna_chain_labels)
    if task_type == "protein_only":
        r.zero_()
    elif task_type == "rna_only":
        p.zero_()
    if task_type in {"protein_only", "joint"} and not p.any():
        raise UndefinedEvaluationTask(
            "active protein side has no interface design sites")
    if task_type in {"rna_only", "joint"} and not r.any():
        raise UndefinedEvaluationTask(
            "active RNA side has no interface design sites")
    return p, r


def make_trajectory_visibility(mask_mode: str, design: torch.Tensor,
                               shell: torch.Tensor) -> torch.Tensor:
    """Return native tokens that are legitimately known at a training stage.

    Interface generation has no future native sequence.  Shell completion may
    condition only on the completed interface and strictly earlier shells.
    Ordinary denoising tasks retain their historical fixed-token semantics.
    """
    design = torch.as_tensor(design, dtype=torch.bool)
    shell = torch.as_tensor(shell, dtype=torch.long)
    if design.shape != shell.shape:
        raise ValueError("design mask and shell labels must have identical shape")
    if mask_mode in {"interface_region", "interface_block"}:
        # Non-design residues are fixed context in an inverse-folding task.
        # Hiding them made interface-only evaluation a harder sequence
        # inpainting task and also leaked the wrong semantics into priors.
        return ~design
    if mask_mode == "shell_completion":
        selected = torch.unique(shell[design])
        if not len(selected):
            return torch.zeros_like(design)
        if len(selected) != 1:
            raise ValueError("shell completion must design exactly one shell")
        return shell < int(selected.item())
    return ~design


def make_hierarchical_decode_ranks(protein_design: torch.Tensor, rna_design: torch.Tensor,
                                   protein_shell: torch.Tensor, rna_shell: torch.Tensor,
                                   seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create one global order: interface block, shells 1..3, then distal.

    Ties inside a shell are deterministically shuffled across both polymers;
    ranks therefore remain globally causal rather than polymer-local.
    """
    pd, rd = protein_design.bool(), rna_design.bool()
    if protein_shell.shape != pd.shape or rna_shell.shape != rd.shape:
        raise ValueError("shell labels must match design masks")
    queue: list[tuple[int, str, int]] = []
    queue.extend((int(protein_shell[i]), "p", int(i)) for i in torch.where(pd)[0])
    queue.extend((int(rna_shell[i]), "r", int(i)) for i in torch.where(rd)[0])
    generator = torch.Generator().manual_seed(seed)
    tie = torch.rand(len(queue), generator=generator).tolist()
    queue = [item for _, item in sorted(zip(tie, queue), key=lambda x: (x[1][0], x[0]))]
    pr = torch.full(pd.shape, -1, dtype=torch.long)
    rr = torch.full(rd.shape, -1, dtype=torch.long)
    for rank, (_, side, index) in enumerate(queue):
        (pr if side == "p" else rr)[index] = rank
    return pr, rr


def make_paired_hierarchical_decode_ranks(
        protein_design: torch.Tensor, rna_design: torch.Tensor,
        protein_shell: torch.Tensor, rna_shell: torch.Tensor,
        pair_edge_index: torch.Tensor, seed: int,
        pair_edge_scores: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank contacting cross-polymer sites as simultaneous causal groups.

    Safe-geometry contacts are scheduled independently in each shell.  A
    connected local hub gets one primary simultaneous pair and each additional
    neighbor is emitted in a consecutive fan-out rank.  This preserves
    one-to-many contact structure without assigning duplicate ranks within a
    polymer, which the frozen prior wrapper explicitly rejects.  A contact
    joining two already-created groups is left to the subsequent causal order
    rather than merging unrelated groups.
    """
    pd, rd = protein_design.bool(), rna_design.bool()
    ps, rs = protein_shell.long(), rna_shell.long()
    if ps.shape != pd.shape or rs.shape != rd.shape:
        raise ValueError("shell labels must match design masks")
    edges = torch.as_tensor(pair_edge_index, dtype=torch.long)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("pair_edge_index must have shape [2, E]")
    scores = (torch.zeros(edges.shape[1]) if pair_edge_scores is None
              else torch.as_tensor(pair_edge_scores, dtype=torch.float32))
    if scores.shape != (edges.shape[1],):
        raise ValueError("pair_edge_scores must have shape [E]")
    generator = torch.Generator().manual_seed(seed)
    groups: list[tuple[int, list[tuple[str, int]]]] = []
    max_shell = int(max(ps[pd].max() if pd.any() else 0,
                        rs[rd].max() if rd.any() else 0))
    for shell in range(max_shell + 1):
        pset = {int(i) for i in torch.where(pd & (ps == shell))[0]}
        rset = {int(i) for i in torch.where(rd & (rs == shell))[0]}
        candidates = [(float(scores[e]), int(p), int(r))
                      for e, (p, r) in enumerate(edges.T.tolist())
                      if int(p) in pset and int(r) in rset]
        # Highest identity-neutral geometry score wins. Stable index tie-breaks
        # keep the protocol deterministic; callers pass negative safe distance.
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        shell_groups: list[list[tuple[str, int]]] = []
        p_group: dict[int, int] = {}
        r_group: dict[int, int] = {}
        for _, p, r in candidates:
            p_index = p_group.get(p)
            r_index = r_group.get(r)
            if p_index is None and r_index is None:
                p_index = len(shell_groups)
                shell_groups.append([("p", p), ("r", r)])
                p_group[p] = p_index
                r_group[r] = p_index
            elif p_index is not None and r_index is None:
                # Fan out the additional RNA neighbor after the hub pair.
                # Keeping it in a new group preserves per-side rank uniqueness
                # while making the already-decoded hub visible to it.
                r_index = len(shell_groups)
                shell_groups.append([("r", r)])
                r_group[r] = r_index
            elif p_index is None and r_index is not None:
                # Symmetric fan-out for a multi-protein contact hub.
                p_index = len(shell_groups)
                shell_groups.append([("p", p)])
                p_group[p] = p_index
            # If both endpoints are already assigned to different groups,
            # retain the deterministic groups and leave this extra edge for
            # later decoding rather than creating a giant shell-wide group.
        groups.extend((shell, group) for group in shell_groups)
        used_p = set(p_group)
        used_r = set(r_group)
        p_singles = [("p", p) for p in sorted(pset - used_p)]
        r_singles = [("r", r) for r in sorted(rset - used_r)]
        # Alternate unmatched sites, and flip the starting polymer across
        # seeds/shells so there is no permanent directional advantage.
        first, second = ((r_singles, p_singles) if (seed + shell) % 2 == 0
                         else (p_singles, r_singles))
        for offset in range(max(len(first), len(second))):
            if offset < len(first):
                groups.append((shell, [first[offset]]))
            if offset < len(second):
                groups.append((shell, [second[offset]]))
    pr = torch.full(pd.shape, -1, dtype=torch.long)
    rr = torch.full(rd.shape, -1, dtype=torch.long)
    for rank, (_, group) in enumerate(groups):
        for side, index in group:
            (pr if side == "p" else rr)[index] = rank
    return pr, rr


def make_global_decode_ranks(protein_design: torch.Tensor, rna_design: torch.Tensor,
                             policy: str, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if policy not in {"protein_first", "rna_first", "joint_random", "alternating",
                      "protein_first_reverse", "rna_first_reverse", "alternating_reverse"}:
        raise ValueError("unsupported strict global decode policy")
    pd, rd = protein_design.bool(), rna_design.bool()
    p_sites = [("p", int(i)) for i in torch.where(pd)[0]]
    r_sites = [("r", int(i)) for i in torch.where(rd)[0]]
    reverse = policy.endswith("_reverse")
    if reverse:
        p_sites, r_sites = list(reversed(p_sites)), list(reversed(r_sites))
    base_policy = policy.removesuffix("_reverse")
    queue = p_sites + r_sites if base_policy == "protein_first" else r_sites + p_sites
    if policy == "joint_random":
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(queue), generator=generator).tolist()
        queue = [queue[i] for i in order]
    elif base_policy == "alternating":
        queue = []
        for index in range(max(len(p_sites), len(r_sites))):
            if index < len(p_sites):
                queue.append(p_sites[index])
            if index < len(r_sites):
                queue.append(r_sites[index])
    pr = torch.full(pd.shape, -1, dtype=torch.long)
    rr = torch.full(rd.shape, -1, dtype=torch.long)
    for rank, (side, index) in enumerate(queue):
        (pr if side == "p" else rr)[index] = rank
    return pr, rr


def partner_visibility(target_rank: torch.Tensor, partner_rank: torch.Tensor,
                       partner_fixed: torch.Tensor) -> torch.Tensor:
    """Return [target, partner] visibility with strict causal ordering."""
    tr = target_rank.long().unsqueeze(1)
    pr = partner_rank.long().unsqueeze(0)
    fixed = partner_fixed.bool().unsqueeze(0)
    return fixed | ((pr >= 0) & (pr < tr))

