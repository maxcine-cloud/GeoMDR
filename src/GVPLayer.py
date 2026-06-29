import torch.nn as nn
import dgl
from base import *
from GVP import *
from seed import *
set_seed(42)

@register_collate_func(dgl.batch)
@register_to_device(True)
class ProteinGVP(EncoderLayer):
    def __init__(self, node_in_dim, node_h_dim, edge_in_dim, edge_h_dim, drop_rate):
        super(ProteinGVP, self).__init__()
        self.output_shape = 128 
        self.encoder = GVP_encoder(node_in_dim, node_h_dim, edge_in_dim, edge_h_dim, drop_rate)
        ns, _ = node_h_dim    

        self.dense = nn.Sequential(
            nn.Linear(ns, ns),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate),)
        
    @staticmethod
    def default_config(task, method):
        
        config_map = {
            "drug": {
                "GCN": {"in_feats": 74}
            },
            
            "prot_3d": {
                "GCN": {"in_feats": 25},
                "GCN_ESM": {"in_feats": 345},
                "GVP":{}
            }
        }
    
        task_config = config_map.get(task, {})
        return task_config.get(method, {})
    
    def get_output_shape(self):
        return self.output_shape
    
    def forward(self, g): 
        g = g.to(self.device)
        
        h_V = (g.ndata['s'], g.ndata['v'])
        h_E = (g.edata['s'], g.edata['v'])
        
        x = self.encoder(g, h_V, h_E) 
        
        with g.local_scope():
            g.ndata['h'] = x
            x = dgl.max_nodes(g, 'h')
            
        out = self.dense(x)
        
        return out

class GVP_encoder(nn.Module):
    def __init__(self, node_in_dim, node_h_dim, edge_in_dim, edge_h_dim,
                 drop_rate, num_layers=3):
        super(GVP_encoder, self).__init__()

        node_in_dim = (node_in_dim[0], node_in_dim[1])

        self.W_v = nn.Sequential(
            LayerNorm(node_in_dim),
            GVP(node_in_dim, node_h_dim)
        )
        
        self.W_e = nn.Sequential(
            LayerNorm(edge_in_dim),
            GVP(edge_in_dim, edge_h_dim)
        )

        self.layers = nn.ModuleList(
                GVPConvLayer(
                    node_h_dim, 
                    edge_h_dim, 
                    n_message=3, 
                    n_feedforward=3, 
                    drop_rate=drop_rate)
            for _ in range(num_layers))
        
        ns, _ = node_h_dim

        self.W_out = nn.Sequential(
            LayerNorm(node_h_dim),
            GVP(node_h_dim, (ns, 0)))
        


    def forward(self, g, h_V, h_E):
        """
        Forward pass function that processes input nodes, edges, and optional sequence features
        :param g: dgl graph
        :param h_V: tuple (s, V) of node embeddings
        :param h_E: tuple (s, V) of edge embeddings
        """
        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)

        for layer in self.layers:
            h_V = layer(g, h_V, h_E)

        out = self.W_out(h_V)

        return out