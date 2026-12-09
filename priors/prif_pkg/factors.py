"""One undirected rectangular factor table; exact local conditionals."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .vendor.potts import neighbor_candidate_values


def double_center(table: torch.Tensor) -> torch.Tensor:
    table = table.float()
    return table-table.mean(-1,keepdim=True)-table.mean(-2,keepdim=True)+table.mean((-1,-2),keepdim=True)


@dataclass
class FactorTables:
    up: torch.Tensor   # [Np,20]
    ur: torch.Tensor   # [Nr,4]
    j: torch.Tensor    # [E,20,4], gate ALREADY applied
    p: torch.Tensor   # [E]
    r: torch.Tensor   # [E]
    contact_logits: torch.Tensor | None = None # [E,3], auxiliary only

    def detached(self):
        contact = None if self.contact_logits is None else self.contact_logits.detach()
        return FactorTables(self.up.detach(),self.ur.detach(),self.j.detach(),self.p,self.r,contact)

    def score(self, ps: torch.Tensor, rs: torch.Tensor, chunk_size: int = 256):
        """Exact factor score for candidate pairs, O(BE), never an Np*Nr*80 tensor."""
        if ps.ndim == 1:
            ps,rs = ps[None],rs[None]
        if ps.shape[0]!=rs.shape[0]:
            raise ValueError('Candidate batch sizes disagree')
        result = []
        ip = torch.arange(self.up.shape[0],device=ps.device)
        ir = torch.arange(self.ur.shape[0],device=ps.device)
        e = torch.arange(self.p.numel(),device=ps.device)
        for offset in range(0,ps.shape[0],chunk_size):
            a,b = ps[offset:offset+chunk_size],rs[offset:offset+chunk_size]
            result.append(self.up[ip[None],a].sum(-1)+self.ur[ir[None],b].sum(-1)
                          +self.j[e[None],a[:,self.p],b[:,self.r]].sum(-1))
        return torch.cat(result)

    def local(self, ps, rs):
        """All single-site factor logits given the remaining current sequence."""
        pval = neighbor_candidate_values(self.j,rs[self.r])
        rval = neighbor_candidate_values(self.j.transpose(-1,-2),ps[self.p])
        lp = self.up.index_add(0,self.p,pval)
        lr = self.ur.index_add(0,self.r,rval)
        return lp,lr

    def pair(self, ps, rs, edge_ids, local=None):
        """All 80 candidates for selected edges, up to a candidate-independent constant.

        Subtract both contributions of the selected edge from the two singleton
        conditionals, then reinsert its joint table ONCE. All other incident edges
        remain. This avoids the common two-target double-counting bug.
        """
        lp,lr = self.local(ps,rs) if local is None else local
        p,r,J = self.p[edge_ids],self.r[edge_ids],self.j[edge_ids]
        p_without = lp[p]-neighbor_candidate_values(J,rs[r])
        r_without = lr[r]-neighbor_candidate_values(J.transpose(-1,-2),ps[p])
        return p_without[:,:,None]+r_without[:,None,:]+J

    def regularization(self):
        j_penalty = self.j.square().mean() if self.j.numel() else self.up.sum()*0
        return self.up.square().mean()+self.ur.square().mean()+j_penalty
