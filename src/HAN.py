import torch
import torch.nn as nn
import torch.nn.functional as thfn
import dgl
from typing import Dict, List, Tuple, Iterable, Union
from dgl.nn import GATConv
from collections import defaultdict
from seed import *
set_seed(42)

def reset_linear(linear_layer: nn.Module):
    gain = nn.init.calculate_gain('relu')
    nn.init.xavier_normal_(linear_layer.weight, gain=gain)
    
    if linear_layer.bias is not None:
        nn.init.zeros_(linear_layer.bias)


def reset_linear_in_seq(seq_linear):
    for layer in seq_linear:
        if isinstance(layer, nn.Linear):
            reset_linear(layer)



class HANSemanticAttn(nn.Module):

    def __init__(self, dim_in: int, dim_hidden: int = 256):
        super(HANSemanticAttn, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.Tanh(),
            nn.Linear(dim_hidden, 1, bias=False)
        )

    def reset_parameters(self):
        reset_linear_in_seq(self.project)

    def forward(self, z: torch.Tensor): 
        w = self.project(z)  
        alpha = torch.softmax(w, dim=1) 
        return torch.sum(alpha * z, 1) 


class HAN(nn.Module):
    """
    From https://github.com/TOJSSE-iData/CGMS
    """
    def __init__(
        self,
        drug_dim_in: int,
        cell_dim_in: int,
        dim_out: int,
        n_head: int = 4,
        dpr_feat: float = 0.2,
        dpr_attn: float = 0.2,
    ):
        super(HAN, self).__init__()
        
        self.dim_ins = {
            'p': drug_dim_in,
            'd': cell_dim_in
        }
        
        self.meta_paths = self.get_metapaths()
        self.n_head = n_head
        self.dim_out = dim_out


        self.gat_layers = nn.ModuleDict()
        
        for mp in self.meta_paths: 
            if mp[0] == mp[-1]: 
                in_feats = self.dim_ins[mp[0]]
            else:
                in_feats = (self.dim_ins[mp[0]], self.dim_ins[mp[-1]])
                
            self.gat_layers[mp] = GATConv(
                in_feats=in_feats, out_feats=dim_out, num_heads=n_head,
                feat_drop=dpr_feat, attn_drop=dpr_attn, activation=thfn.leaky_relu
            )


        self.semantic_attn = nn.ModuleDict({
            'p': HANSemanticAttn(self.dim_out * self.n_head, 128),
            'd': HANSemanticAttn(self.dim_out * self.n_head, 128)
        })

    @staticmethod
    def get_metapaths():
        return ('p2p', 'p2d', 'd2p', 'd2d')

    @staticmethod
    def get_graph_by_metapath(metapath: str, n_p: int = 30, p_index=None) -> dgl.DGLGraph:
        if metapath not in HAN.get_metapaths():
            raise NotImplementedError(f'unsupported metapath {metapath}')
        
        src_nodes = []
        dst_nodes = []
        
        if metapath == 'p2p' and p_index is not None:
            src_nodes.extend(p_index[0].tolist())
            dst_nodes.extend(p_index[1].tolist())


        elif metapath == 'p2d':
            src_nodes.extend(range(n_p))
            dst_nodes.extend([0] * n_p)
            
        elif metapath == 'd2p':
            src_nodes.extend([0] * n_p)
            dst_nodes.extend(range(n_p))

        type_metapath = (metapath[0], metapath, metapath[-1]),(torch.tensor(src_nodes, dtype=torch.int64), torch.tensor(dst_nodes, dtype=torch.int64))

        return type_metapath

    def reset_parameters(self):

        for k in self.gat_layers:
            self.gat_layers[k].reset_parameters()
            
        for k in self.semantic_attn:
            self.semantic_attn[k].reset_parameters()

    def forward(
        self,
        graphs: Dict[Tuple[str, str], dgl.DGLGraph],
        feats: Dict[str, torch.Tensor],
        index
        
    ):
        map_graph_dict={
        rel: (rel[0], rel, rel[-1])
        for rel in self.meta_paths
        }
        
        gat_outs = defaultdict(list)
        
        for mp in self.meta_paths:
            g = graphs[map_graph_dict[mp]]
            if mp[0] == mp[-1]:
                feat = feats[mp[0]] 
            else:
                feat = (feats[mp[0]], feats[mp[-1]])

            out = self.gat_layers[mp](g, feat)
            out = out.flatten(1)
            gat_outs[mp[-1]].append(out)
            
        hgat_outs = {}
        
        for e in ['p', 'd']:
            semantic_embeddings = torch.stack(gat_outs[e], dim=1)
            hgat_outs[e] = self.semantic_attn[e](semantic_embeddings)
             
        return hgat_outs