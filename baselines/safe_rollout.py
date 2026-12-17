"""Load external weights and construct their inputs from canonical backbone slots."""
import importlib.util
from pathlib import Path
import sys

import torch

from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET
from .causal_rollout import _ligandmpnn_freerunning_greedy, _na_mpnn_freerunning_greedy


ATOM_NAMES = ("N","CA","C","O","OP1","OP2","P","O5'","C5'","C4'","O4'","C3'","O3'","C2'","O2'","C1'")


def _module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


class ExternalBaselines:
    def __init__(self, root, device, official=True):
        root=Path(root)
        vendor=root/"baselines/third_party"
        weights=root/"weights/baselines"
        for name in ("na_data_utils","na_model_utils","cifutils","pdbutils","obutils","geometry"):
            sys.modules.pop(name,None)
        sys.path.insert(0,str(vendor/"NA-MPNN"))
        import na_model_utils
        from na_data_utils import PDBDataset
        from pdbutils import PDBParser

        dataset=PDBDataset(cif_parser=None,pdb_parser=PDBParser(),atom_list_to_save=list(ATOM_NAMES),
                           parse_protein=1,parse_dna=0,parse_rna=1,parse_rna_as_dna=0,na_shared_tokens=1,
                           protein_backbone_occ_cutoff=0.,rna_backbone_occ_cutoff=0.,
                           crop_large_structures=0,na_ref_atom="C1'",parse_ppms=0)
        self.dataset=dataset
        sys.path.insert(0,str(vendor/"LigandMPNN"))
        self.lig_data=_module("_prmpnn_lig_data",vendor/"LigandMPNN/data_utils.py")
        self.lig_model=_module("_prmpnn_lig_model",vendor/"LigandMPNN/model_utils.py")
        protein_tokens={dataset.restype_3_to_1[key]:dataset.restype_to_int[key] for key in dataset.protein_restypes}
        self.p_cols=torch.tensor([protein_tokens[c] for c in PROTEIN_ALPHABET],device=device)
        self.r_cols=torch.tensor([dataset.restype_to_int[c] for c in RNA_ALPHABET],device=device)
        self.p_reverse=torch.zeros(33,dtype=torch.long,device=device)
        self.p_reverse[self.p_cols]=torch.arange(20,device=device)
        models=(("retrained",""),("official","_official")) if official else (("retrained",""),)
        self.na={}
        self.ligand={}
        for name,suffix in models:
            n=na_model_utils.ProteinMPNN(
                node_features=128,edge_features=128,hidden_dim=128,num_encoder_layers=3,num_decoder_layers=3,
                k_neighbors=32,dropout=.1,atom_dict=dataset.atom_dict,restype_to_int=dataset.restype_to_int,
                polytype_to_int=dataset.polytype_to_int,protein_augment_eps=0.,dna_augment_eps=0.,rna_augment_eps=0.,
                decode_protein_first=0,na_ref_atom="C1'",include_pred_na_N=1,device=device,vocab=33,num_letters=33)
            l=self.lig_model.ProteinMPNN(
                node_features=128,edge_features=128,hidden_dim=128,num_encoder_layers=3,num_decoder_layers=3,
                k_neighbors=32,device=device,atom_context_num=16,model_type="ligand_mpnn")
            for model, stem in ((n,"na_mpnn"),(l,"ligandmpnn")):
                checkpoint=torch.load(weights/f"{stem}{suffix}.pt",map_location=device,weights_only=False)
                model.to(device)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.eval()
            self.na[name]=n
            self.ligand[name]=l

    def features(self, structure):
        p,r=structure.protein,structure.rna
        pseq,rseq=structure.targets
        device=p.coords.device
        p_mask=torch.ones(p.n,dtype=torch.long,device=device)
        r_mask=torch.ones(r.n,dtype=torch.long,device=device)
        protein=torch.cat((p_mask,torch.zeros_like(r_mask)))
        rna=1-protein
        _,chains=torch.unique(torch.cat((p.chain_labels,r.chain_labels+r.chain_labels.min().neg()+p.chain_labels.max()+1)),
                              sorted=True,return_inverse=True)
        polytype=self.dataset.polytype_to_int
        na={"X":torch.cat((p.coords,r.coords)), "X_m":torch.cat((p.atom_mask,r.atom_mask)).to(torch.int32),
            "S":torch.cat((self.p_cols[pseq],self.r_cols[rseq])), "mask":torch.ones_like(protein),
            "R_idx":torch.cat((p.residue_idx,r.residue_idx)), "chain_labels":chains,
            "protein_mask":protein,"rna_mask":rna,"dna_mask":torch.zeros_like(rna),
            "R_polymer_type":protein*polytype["PP"]+rna*polytype["RNA"]}
        na={k:v[None] for k,v in na.items()}
        symbols={"OP1":"O","OP2":"O"}
        elements=torch.tensor([self.lig_data.element_list.index(symbols.get(atom,atom[0]))+1
                               for atom in ATOM_NAMES],device=device)
        y=r.coords[r.atom_mask]
        y_t=elements[None].expand(r.n,-1)[r.atom_mask]
        count=len(y)
        if count < 16:
            y=torch.cat((y,y.new_zeros((16-count,3))))
            y_t=torch.cat((y_t,y_t.new_zeros((16-count,))))
        lig={"X":p.coords[:,:4],"mask":p.atom_mask[:,:4].all(-1).float(),
             "S":torch.zeros_like(pseq),"R_idx":p.residue_idx,"chain_labels":chains[:p.n],"chain_mask":p_mask,
             "Y":y,"Y_t":y_t,"Y_m":(torch.arange(len(y),device=device)<count).float()}
        ligand = self.lig_data.featurize(lig,cutoff_for_score=8.,use_atom_context=True,
                                         number_of_ligand_atoms=16,model_type="ligand_mpnn")
        ligand["S"] = pseq[None]
        return na, ligand

    @torch.no_grad()
    def predict(self, structure, task, features, name="retrained", hybrid=False):
        na,ligand=features
        p_design,r_design=task.design
        p_rank,r_rank=task.ranks
        p=None
        if p_design.any():
            p=_ligandmpnn_freerunning_greedy(self.ligand[name],ligand,p_design,p_rank,
                                             self.lig_model.cat_neighbors_nodes)
        n=_na_mpnn_freerunning_greedy(self.na[name],na,structure.protein.n,structure.rna.n,
                                      p_design,r_design,p_rank,r_rank,self.p_cols,self.p_reverse,self.r_cols,
                                      protein_rollout=p if hybrid else None)
        return n,p
