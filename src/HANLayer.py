import torch
import torch.nn as nn
import dgl
from base import InteractionLayer
from typing import Dict, List, Tuple, Iterable, Union
from HAN import *

from seed import *
set_seed(42)

class HANLayer(InteractionLayer):
    def __init__(
        self, p_dim_in = 128, d_dim_in = 128, dim_hidden = 64, n_head = 2, n_layer: int = 3, drop_out = 0.1,) -> None:
        super(HANLayer, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.p_dim_in = p_dim_in
        self.d_dim_in = d_dim_in
        self.dim_hidden = dim_hidden 
        self.n_head = n_head 
        
        han_out_dim = self.dim_hidden * self.n_head 
        
        self.output_dim = 64
        self.hans = nn.ModuleList() 


        self.hans.append(HAN( self.p_dim_in, self.d_dim_in, self.dim_hidden, self.n_head ))

        for _ in range(n_layer - 1):
            self.hans.append(HAN(  han_out_dim, han_out_dim, self.dim_hidden, self.n_head ))
        
        self.reset_parameters()

    def get_output_shape(self):
        return self.output_dim
        
    @staticmethod
    def get_metapaths() -> Tuple[str]:
        return HAN.get_metapaths()
    
    @staticmethod
    def get_graph_by_metapath(metapath: str, n_d: int =1, n_p: int = 30, p_index=None) -> dgl.DGLGraph:
        return HAN.get_graph_by_metapath(metapath, n_p, p_index = p_index)
    
    def reset_parameters(self) -> None: 
        for layer in self.hans:
            layer.reset_parameters()

    def read_out(self, feats):
        return feats['d']
    

    def build_graph(self, batch_size, p_index, num_p,feats):
        graphs_list = []
        
        for b, si_p_index, num in zip(range(batch_size), p_index, num_p): 
            rels=[]
            
            for metapath in self.get_metapaths():
                if metapath == 'p2p':
                    rels.append(self.get_graph_by_metapath(metapath, p_index=si_p_index, n_p=num))
                else:
                    rels.append(self.get_graph_by_metapath(metapath, n_p=num))


            g = dgl.heterograph({
                rel[0]:rel[1]
                for rel in rels})

            g = dgl.add_self_loop(g, etype=('p', 'p2p', 'p'))
            g = dgl.add_self_loop(g, etype=('d', 'd2d', 'd'))   
            
            g = g.to(self.device)  
            
            g.nodes['p'].data['h'] = feats['p'][b, :num, :].reshape(-1, self.p_dim_in) 
            g.nodes['d'].data['h'] = feats['d'][b].reshape(-1, self.d_dim_in)       
                            
            graphs_list.append(g)  


        batched_graph = dgl.batch(graphs_list)
        
        graphs = {
            rel[0]:batched_graph[rel[0][1]]
            for rel in rels
        }     
        
        return graphs, batched_graph
        
    def forward(self, x, y, p_index):
        """
        x:protein
        y:drug
        """
        feats = {
            'p': x[0].view(-1, 30, self.p_dim_in),
            'd': y.view(-1, 1, self.d_dim_in)
        }
        
        batch_size = x[0].shape[0]

        g_dict,batched_graph = self.build_graph(batch_size, p_index, x[1], feats)
        
        fea_dict = {'p': batched_graph.nodes['p'].data['h'].to(self.device),
                    'd': batched_graph.nodes['d'].data['h'].to(self.device)}  
        
        for han in self.hans:
            feats = han(g_dict, fea_dict, x[1])

        out = self.read_out(feats)
        
        return out

