"""Exact fixed-order scoring with cached structure encodings.

Decoder arithmetic adapted from ProteinMPNN forward/sample and NA-MPNN
inference/model_utils.py score/sample; their MIT notices are in licenses/.
The O(N^2) permutation mask is replaced by an equivalent O(NK) rank comparison.
Only ENCODER outputs are reusable across sequence changes. Full decoder
likelihoods, including changed downstream terms, are always recomputed.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from ..schema import Backbone
from ..runtime import digest
from ..vendor.mpnn import gather_nodes,cat_neighbors_nodes


@dataclass
class EncodedBackbone:
    h: torch.Tensor    # [1,N,H]
    e: torch.Tensor    # [1,N,K,H]
    idx: torch.Tensor  # [1,N,K]
    mask: torch.Tensor # [1,N]
    order: torch.Tensor # [1,N]
    features: dict

    @property
    def n(self):
        return self.h.shape[1]

    @property
    def device(self):
        return self.h.device


def sparse_causal_mask(order: torch.Tensor, idx: torch.Tensor):
    rank = torch.argsort(order, dim=-1)
    ranks_j = gather_nodes(rank.unsqueeze(-1),idx).squeeze(-1)
    return (ranks_j<rank.unsqueeze(-1)).unsqueeze(-1).float()


class MPNNPrior:
    """An immutable MPNN expert, with explicit canonical-token normalization.

    Q uses the pretrained decoder logits renormalized over the design alphabet
    (20 canonical AA or 4 RNA). This is stated explicitly: it is not the raw
    21/33-class likelihood and cannot be compared to it without matching rules.
    """
    def __init__(self, model: nn.Module, token_ids: list[int], backend: str,
                 device='cpu', seed: int = 0, order_mode: str = 'random_fixed',
                 metadata=None, provenance=None, candidate_batch: int = 32,
                 score_mode: str = 'full_sequence_delta'):
        if backend not in ('protein','rna'):
            raise ValueError('backend must be protein or rna')
        if len(token_ids) != len(set(token_ids)):
            raise ValueError('Canonical tokens map to duplicate upstream tokens')
        if (order_mode not in ('forward','random_fixed') or candidate_batch<1 or
                score_mode not in ('full_sequence_delta','site_log_odds')):
            raise ValueError('Invalid scoring protocol')
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        for attr in ('W_s','W_out','decoder_layers'):
            if not hasattr(model,attr):
                raise TypeError(f'Model lacks MPNN protocol attribute: {attr}')
        if any(t<0 or t>=model.W_s.num_embeddings or t>=model.W_out.out_features for t in token_ids):
            raise ValueError('Canonical token mapping lies outside model vocabulary')
        self.device = torch.device(device)
        self.token_ids = torch.tensor(token_ids,dtype=torch.long,device=device)
        self.backend,self.seed,self.order_mode = backend,seed,order_mode
        self.metadata = metadata
        self.provenance = provenance or {'kind':'explicit_test_fixture'}
        self.candidate_batch = candidate_batch
        self.score_mode = score_mode
        self.hidden_dim = model.W_s.embedding_dim
        self.alphabet_size = len(token_ids)
        self.protocol = {'backend':backend,'seed':seed,'order_mode':order_mode,
                         'canonical_token_ids':token_ids,'alphabet_policy':'per_step_canonical_renormalization',
                         'score':score_mode,'version':3,
                         'source':self.provenance}
        self.fingerprint = digest(self.protocol)

    def _order(self,n:int,structure_id:str):
        if self.order_mode=='forward':
            return torch.arange(n,device=self.device)[None]
        local_seed = int.from_bytes(hashlib.sha256(f'{self.seed}|{self.backend}|{structure_id}'.encode()).digest()[:8],'little')%(2**63-1)
        generator = torch.Generator().manual_seed(local_seed)
        return torch.randperm(n,generator=generator)[None].to(self.device)

    @torch.no_grad()
    def encode(self, backbone: Backbone, structure_id: str) -> EncodedBackbone:
        if backbone.kind != self.backend:
            raise ValueError('Backbone type and prior do not match')
        b = backbone.to(self.device).validate()
        mask = torch.ones(1,b.n,device=self.device)
        if self.backend=='protein':
            X = b.coords[:,:4][None]
            # Supports official model without an encode() method.
            E,idx = self.model.features(X,mask,b.residue_idx[None],b.chain_labels[None])
            h = E.new_zeros((1,b.n,E.shape[-1]))
            e = self.model.W_e(E)
            attend = gather_nodes(mask.unsqueeze(-1),idx).squeeze(-1)*mask.unsqueeze(-1)
            for layer in self.model.encoder_layers:
                h,e = layer(h,e,idx,mask,attend)
            features = {'X':X,'mask':mask,'R_idx':b.residue_idx[None],'chain_labels':b.chain_labels[None]}
        else:
            if self.metadata is None:
                raise ValueError('RNA model requires its original atom/token/polymer metadata')
            atom_dict = self.metadata.atom_dict
            from ..schema import ATOM_INDEX
            if set(atom_dict)-set(ATOM_INDEX):
                raise ValueError('RNA prior requires non-backbone atoms; target leakage must be resolved explicitly')
            ordered = sorted(atom_dict,key=atom_dict.get)
            if list(sorted(atom_dict.values()))!=list(range(len(atom_dict))):
                raise ValueError('RNA atom index mapping is not contiguous')
            atom_ids = [ATOM_INDEX[a] for a in ordered]
            features = {'X':b.coords[:,atom_ids][None],'X_m':b.atom_mask[:,atom_ids][None].int(),
                        'mask':mask,'S':torch.full((1,b.n),int(self.token_ids[0]),device=self.device,dtype=torch.long),
                        'R_idx':b.residue_idx[None].int(),'chain_labels':b.chain_labels[None],
                        'protein_mask':torch.zeros_like(mask,dtype=torch.int),
                        'dna_mask':torch.zeros_like(mask,dtype=torch.int),
                        'rna_mask':torch.ones_like(mask,dtype=torch.int),
                        'R_polymer_type':torch.full((1,b.n),int(self.metadata.polytype_to_int['RNA']),device=self.device,dtype=torch.long)}
            h,e,idx = self.model.encode(features)
        if not torch.isfinite(h).all() or not torch.isfinite(e).all():
            raise ValueError('Nonfinite frozen encoder outputs')
        return EncodedBackbone(h.detach(),e.detach(),idx,mask,self._order(b.n,structure_id),features)

    def _log_probs(self, ctx: EncodedBackbone, tokens: torch.Tensor):
        batch = tokens.shape[0]
        h = ctx.h.expand(batch,-1,-1)
        e = ctx.e.expand(batch,-1,-1,-1)
        idx = ctx.idx.expand(batch,-1,-1)
        mask = ctx.mask.expand(batch,-1)
        hs = self.model.W_s(self.token_ids[tokens])
        h_es = cat_neighbors_nodes(hs,e,idx)
        h_ex = cat_neighbors_nodes(torch.zeros_like(hs),e,idx)
        h_exv = cat_neighbors_nodes(h,h_ex,idx)
        backward = sparse_causal_mask(ctx.order,ctx.idx).expand(batch,-1,-1,-1)
        bw,fw = mask[:,:,None,None]*backward,mask[:,:,None,None]*(1-backward)
        encoder_fw = fw*h_exv
        for layer in self.model.decoder_layers:
            h = layer(h,bw*cat_neighbors_nodes(h,h_es,idx)+encoder_fw,mask)
        # full pretrained head -> select canonical outputs -> normalize once
        return F.log_softmax(self.model.W_out(h).index_select(-1,self.token_ids).float(),dim=-1)

    @torch.no_grad()
    def log_probs(self,ctx,tokens):
        if tokens.ndim==1:
            tokens=tokens[None]
        self._validate_tokens(ctx,tokens)
        return torch.cat([self._log_probs(ctx,c) for c in tokens.split(self.candidate_batch)],dim=0)

    def _validate_tokens(self,ctx,tokens):
        if tokens.ndim!=2 or tokens.shape[1]!=ctx.n or tokens.dtype!=torch.long or tokens.shape[0]<1:
            raise ValueError('Candidate sequences must be nonempty LongTensor [B,N]')
        if tokens.device!=ctx.device or (tokens<0).any() or (tokens>=self.alphabet_size).any():
            raise ValueError('Candidate tokens invalid or on wrong device')

    @torch.no_grad()
    def score(self,ctx,tokens):
        if tokens.ndim==1:
            tokens=tokens[None]
        self._validate_tokens(ctx,tokens)
        scores=[]
        for part in tokens.split(self.candidate_batch):
            lp=self._log_probs(ctx,part)
            scores.append(lp.gather(-1,part.unsqueeze(-1)).squeeze(-1).double().sum(-1))
        return torch.cat(scores)

    @torch.no_grad()
    def mutation_blocks(self,ctx,native,start=0,sites_per_block=4,sites=None):
        """Stream mutation features under the explicitly configured score mode."""
        sites=torch.arange(ctx.n,device=ctx.device) if sites is None else sites.to(ctx.device,dtype=torch.long)
        if sites.ndim!=1 or (sites<0).any() or (sites>=ctx.n).any() or len(sites)!=len(torch.unique(sites)):
            raise ValueError('Mutation sites must be unique valid indices')
        if self.score_mode == 'site_log_odds':
            log_probs = self._log_probs(ctx, native[None])[0]
            native_log_probs = log_probs.gather(-1, native[:, None])
            scores = (log_probs - native_log_probs).float()
            scores[torch.arange(ctx.n, device=ctx.device), native] = 0.
            # One decoder call produces the complete table. Publish it as one
            # atomic block; tiny per-site fsyncs dominate runtime on Windows.
            if start < len(sites):
                yield start, scores[sites[start:]]
            return
        base=self.score(ctx,native)[0]
        alphabet=torch.arange(self.alphabet_size,device=ctx.device)
        for offset in range(start,len(sites),sites_per_block):
            block_sites=sites[offset:offset+sites_per_block]
            variants=native[None].repeat(len(block_sites)*self.alphabet_size,1)
            variants[torch.arange(len(variants),device=ctx.device),block_sites.repeat_interleave(self.alphabet_size)]=alphabet.repeat(len(block_sites))
            scores=(self.score(ctx,variants)-base).reshape(len(block_sites),self.alphabet_size).float()
            # Avoid accumulating numerical round-off for the exactly native candidate.
            scores[torch.arange(len(block_sites),device=ctx.device),native[block_sites]]=0.
            yield offset,scores

    @torch.no_grad()
    def mutation_scores(self,ctx,native):
        return torch.cat([s for _,s in self.mutation_blocks(ctx,native)],dim=0)

    @torch.no_grad()
    def sample(self,ctx,count:int,fixed:torch.Tensor|None=None,values:torch.Tensor|None=None,
               temperature:float=1.,generator=None,allowed:torch.Tensor|None=None):
        """Incremental AR proposals using the SAME fixed order as score().

        With non-prefix fixed positions this is clamped ancestral generation,
        NOT exact conditional sampling. Exact conditional refinement uses Gibbs.
        No native value at a free position is ever used in proposal generation.
        """
        if count<1 or temperature<=0:
            raise ValueError('count and temperature must be positive')
        n,d,device=ctx.n,ctx.h.shape[-1],ctx.device
        fixed=torch.zeros(n,dtype=torch.bool,device=device) if fixed is None else fixed.to(device)
        values=torch.zeros(n,dtype=torch.long,device=device) if values is None else values.to(device)
        if fixed.shape!=(n,) or fixed.dtype!=torch.bool or values.shape!=(n,) or values.dtype!=torch.long:
            raise ValueError('Invalid fixed mask/value shapes')
        if ((values[fixed]<0)|(values[fixed]>=self.alphabet_size)).any():
            raise ValueError('Fixed residues have invalid identity')
        # Sanitize unknown values so changing hidden test labels cannot affect output.
        values=torch.where(fixed,values,torch.zeros_like(values))
        if allowed is not None:
            allowed=allowed.to(device).bool()
            if allowed.shape!=(n,self.alphabet_size) or not allowed.any(-1).all():
                raise ValueError('Every position must permit at least one canonical token')
            if not allowed[torch.arange(n,device=device)[fixed],values[fixed]].all():
                raise ValueError('Fixed token excluded by allowed alphabet')
        h=ctx.h.expand(count,-1,-1)
        e=ctx.e.expand(count,-1,-1,-1)
        idx=ctx.idx.expand(count,-1,-1)
        mask=ctx.mask.expand(count,-1)
        bw=sparse_causal_mask(ctx.order,ctx.idx).expand(count,-1,-1,-1)
        fw=1-bw
        hs=h.new_zeros(h.shape)
        stack=[h]+[torch.zeros_like(h) for _ in self.model.decoder_layers]
        exv=cat_neighbors_nodes(h,cat_neighbors_nodes(torch.zeros_like(hs),e,idx),idx)*fw
        result=torch.zeros(count,n,dtype=torch.long,device=device)
        for t in ctx.order[0].tolist():
            it=idx[:,t:t+1]
            es=cat_neighbors_nodes(hs,e[:,t:t+1],it)
            for level,layer in enumerate(self.model.decoder_layers):
                msg=bw[:,t:t+1]*cat_neighbors_nodes(stack[level],es,it)+exv[:,t:t+1]
                stack[level+1][:,t:t+1]=layer(stack[level][:,t:t+1],msg,mask[:,t:t+1])
            logits=self.model.W_out(stack[-1][:,t]).index_select(-1,self.token_ids).float()/temperature
            if allowed is not None:
                logits=logits.masked_fill(~allowed[t],-torch.inf)
            chosen=values[t].expand(count) if fixed[t] else torch.multinomial(F.softmax(logits,-1),1,generator=generator).squeeze(-1)
            result[:,t]=chosen
            hs[:,t]=self.model.W_s(self.token_ids[chosen])
        return result

    @torch.no_grad()
    def verify_reference(self,ctx,tokens,atol=2e-5):
        """Compare cached optimized decoder with original model's public scoring API."""
        tokens=tokens.to(ctx.device)
        mapped=self.token_ids[tokens][None]
        if self.backend=='protein':
            f=ctx.features
            ref=self.model(f['X'],mapped,ctx.mask,torch.ones_like(ctx.mask),f['R_idx'],f['chain_labels'],
                           torch.ones_like(ctx.mask),use_input_decoding_order=True,decoding_order=ctx.order)
        else:
            if not hasattr(self.model,'score'):
                raise TypeError('RNA archived inference model needs score(feature_dict) for parity verification')
            features=dict(ctx.features)
            features.update({'S':mapped,'batch_size':1,'chain_mask':torch.ones_like(ctx.mask),
                             'randn':(torch.argsort(ctx.order,dim=-1)+1).float()})
            ref=self.model.score(features)['log_probs']
        reference=F.log_softmax(ref.index_select(-1,self.token_ids).float(),-1)
        optimized=self.log_probs(ctx,tokens)
        error=float((reference-optimized).abs().max())
        if error>atol:
            raise ValueError(f'Prior decoder parity failed: max error {error:.6g} > {atol}; refusing cache generation')
        if self.backend=='rna':
            # Check encoder structural neutrality instead of assuming it.
            f=dict(ctx.features)
            f['S']=torch.full_like(f['S'],int(self.token_ids[-1]))
            h,e,idx=self.model.encode(f)
            if not torch.equal(idx,ctx.idx) or not torch.allclose(h,ctx.h,atol=1e-6) or not torch.allclose(e,ctx.e,atol=1e-6):
                raise ValueError('RNA encoder changes with dummy sequence identity: structural leakage contract failed')
        return {'decoder_max_abs_error':error,'canonical_policy':self.protocol['alphabet_policy']}
