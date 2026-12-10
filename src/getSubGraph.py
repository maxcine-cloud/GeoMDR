import pandas as pd
import numpy as np
import os
from Bio.PDB import PDBParser
import torch
import pickle
import math
import torch_cluster
import dgl
import torch.nn.functional as F
import re
from seed import *
set_seed(42)

def load_helper(path):
    result = []
    with open(path, 'r') as file:
        next(file)
        for line in file:
            line = line.strip()
            elements = line.split('\t')
            result.append(elements)
    data_transposed = list(map(list, zip(*result)))
    return data_transposed

def read_pdb_to_dataframe(entity,pdbPath):
    file= os.path.join(pdbPath,entity+'.pdb')
    target_atoms = ["N", "CA", "C", "O"]
    coord3 = []
    parser = PDBParser()
    structure = parser.get_structure(entity, file)
    for model in structure:
        for chain in model:
            for residue in chain:    
                coord2 = []
                for atom in target_atoms:
                    if atom in residue:
                        vector = residue[atom].get_vector()
                        x, y, z = vector
                        coord1 = [round(x, 3), round(y, 3), round(z, 3)]
                        coord2.append(coord1)
                if coord2:
                    coord3.append(coord2)
    return {"coord": coord3}
 
class getGemoetric_Feature():
    """
    From https://github.com/jingraham/neurips19-graph-protein-design 
    and  https://github.com/arantir123/MpbPPI.
    Returned graphs are of type `torch_geometric.data.Data` with attributes
    """
    def __init__(self,pickle_dir,pdbPath):
        self.pickle_dir = pickle_dir
        self.pdbPath = pdbPath
        self.device='cuda:0'

    def _normalize(self, tensor, dim=-1):
        return torch.nan_to_num(torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True)))

    def _positional_embeddings(self, edge_index, num_embeddings=16, period_range=[2, 1000]):
        d = edge_index[0] - edge_index[1]
        frequency = torch.exp(torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=self.device) * -(np.log(10000.0) / num_embeddings))
        angles = d.unsqueeze(-1) * frequency
        E = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
        return E
    
    def _dihedrals(self, X, eps=1e-7):
        X = torch.reshape(X[:, :3], [3*X.shape[0], 3])
        dX = X[1:] - X[:-1]
        U = self._normalize(dX, dim=-1)
        u_2 = U[:-2]
        u_1 = U[1:-1]
        u_0 = U[2:]
        n_2 = self._normalize(torch.cross(u_2, u_1), dim=-1)
        n_1 = self._normalize(torch.cross(u_1, u_0), dim=-1)
        cosD = torch.sum(n_2 * n_1, -1)
        cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
        D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)
        D = F.pad(D, [1, 2]) 
        D = torch.reshape(D, [-1, 3])
        D_features = torch.cat([torch.cos(D), torch.sin(D)], 1)
        return D_features
    
    def _orientations(self, X):
        forward = self._normalize(X[1:] - X[:-1])
        backward = self._normalize(X[:-1] - X[1:])
        forward = F.pad(forward, [0, 0, 0, 1])
        backward = F.pad(backward, [0, 0, 1, 0])
        return torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)
    
    def _sidechains(self, X):
        n, origin, c = X[:, 0], X[:, 1], X[:, 2]
        c, n = self._normalize(c - origin), self._normalize(n - origin)
        bisector = self._normalize(c + n)
        perp = self._normalize(torch.cross(c, n))
        vec = -bisector * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
        return vec

    def _rbf(self, D, D_min=0., D_max=20., D_count=16):
        D_mu = torch.linspace(D_min, D_max, D_count, device= self.device)
        D_mu = D_mu.view([1, -1])
        D_sigma = (D_max - D_min) / D_count
        D_expand = torch.unsqueeze(D, -1)
        RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
        return RBF

    def get_extra_edge(self,keep_indices):

            forward_pairs = torch.stack([
                torch.arange(len(keep_indices) - 1, device=keep_indices.device),
                torch.arange(1, len(keep_indices), device=keep_indices.device)
            ], dim=0)
            backward_pairs = torch.stack([
                torch.arange(1, len(keep_indices), device=keep_indices.device),
                torch.arange(len(keep_indices)-1, device=keep_indices.device)
            ], dim=0)
            
            return torch.cat([forward_pairs, backward_pairs], dim=1)         


    def get_geome_features(self, output, spatial_graph, seq_feas,name,top_k=400):

        with torch.no_grad():
            esm_embedding, amino_acid_one_hot, amino_acid_property = seq_feas
            esm_embedding = esm_embedding.to(self.device, dtype=torch.float32)
            amino_acid_one_hot = amino_acid_one_hot.to(self.device, dtype=torch.float32)
            amino_acid_property = amino_acid_property.to(self.device, dtype=torch.float32)

            coords = torch.as_tensor(output['coord'], device=self.device, dtype=torch.float32)
            
            mask = torch.isfinite(coords.sum(dim=(1,2)))
            if sum(~mask) != 0:
                print(name,'has inf')
                return
            
            coords[~mask] = np.inf
            X_ca = coords[:, 1]

            pattern = re.compile(r"_([A-Z])(\d+)([A-Z])$")
            target_atom_idx = int(pattern.search(name).group(2)) 
            target_coords = X_ca[target_atom_idx-1].unsqueeze(0)
            
            distances = torch.norm(X_ca - target_coords, dim=1) 
            _, nearest_indices = torch.sort(distances)
            keep_indices = nearest_indices[:top_k]
            keep_indices = torch.sort(keep_indices)[0]

            X_ca=X_ca[keep_indices]
            coords=coords[keep_indices,]

            edge_index = torch_cluster.radius_graph(X_ca, r=10.0)
            adjacent_pairs = self.get_extra_edge(keep_indices)

            combined_src = torch.cat([edge_index[0], adjacent_pairs[0]])
            combined_dst = torch.cat([edge_index[1], adjacent_pairs[1]])

            combined_edge_index = torch.stack([combined_src, combined_dst], dim=0)
            unique_edge_index = torch.unique(combined_edge_index, dim=1)

            g = dgl.graph((unique_edge_index[0], unique_edge_index[1]))


            node_degrees = g.in_degrees() 

            if sum(node_degrees == 0) != 0:
                print(name,' isolated Node Number',sum(node_degrees == 0))
                return     
                          
            pos_embeddings = self._positional_embeddings(unique_edge_index)      
            E_vectors = X_ca[unique_edge_index[0]] - X_ca[unique_edge_index[1]]
            rbf = self._rbf(E_vectors.norm(dim=-1), D_count=16)
            dihedrals = self._dihedrals(coords)
            orientations = self._orientations(X_ca)
            sidechains = self._sidechains(coords)

            node_s = torch.cat([esm_embedding[keep_indices,:], amino_acid_one_hot[keep_indices,:], amino_acid_property[keep_indices,:], dihedrals], dim=1).to(self.device,dtype=torch.float32)

            
            node_v = torch.cat([orientations, sidechains.unsqueeze(-2)], dim=-2)
            edge_s = torch.cat([rbf, pos_embeddings], dim=-1)
            edge_v = self._normalize(E_vectors).unsqueeze(-2)
            node_s, node_v, edge_s, edge_v = map(torch.nan_to_num, (node_s, node_v, edge_s, edge_v))
        
            g.ndata['s'] = node_s
            g.ndata['v'] = node_v
            g.edata['s'] = edge_s
            g.edata['v'] = edge_v
            g.ndata['mask'] = keep_indices

            return g

    def load_graph(self,proteinPath,entity):
        if os.path.exists(proteinPath):
                    with open(proteinPath, 'rb') as file:
                        transformed_entity = pickle.load(file)
                        esm_embedding = transformed_entity.ndata['esm_embedding']
                        amino_acid_one_hot = transformed_entity.ndata['amino_acid_one_hot']
                        amino_acid_property = transformed_entity.ndata['amino_acid_property']
        else:
                    from protein_featurizer import ProteinGraphESMFeaturizer
                    esm2= ProteinGraphESMFeaturizer(self.pdbPath)
                    transformed_entity=esm2.transform(entity)
                    if not os.path.exists(self.pickle_dir):
                            os.makedirs(self.pickle_dir)
                    try:
                            with open(proteinPath, 'wb') as file:
                                pickle.dump(transformed_entity, file)
                    except Exception as e:
                            print(f"pickle_path no cache: {str(e)}") 
                    esm_embedding = transformed_entity.ndata['esm_embedding']
                    amino_acid_one_hot = transformed_entity.ndata['amino_acid_one_hot']
                    amino_acid_property = transformed_entity.ndata['amino_acid_property']                  
        return [esm_embedding, amino_acid_one_hot, amino_acid_property]            

    def getgraph(self, entity,spatial_graph=False):
                WT_entity=entity.split('_')[0]
                if spatial_graph:
                    filename = f'{entity}_geometric_radius.pkl'
                else:
                    filename = f'{entity}_geometric_pair.pkl'
                pickle_path = os.path.join(self.pickle_dir, filename)

                if os.path.exists(pickle_path):
                    print(filename,'already exists!')
                    return
                else:
                    proteinPath = os.path.join(self.pickle_dir, f'{entity}.pkl')
                    MT=self.load_graph(proteinPath, entity)
                    proteinPath = os.path.join(self.pickle_dir, f'{WT_entity}.pkl')
                    WT=self.load_graph(proteinPath, entity)

                    output = read_pdb_to_dataframe(entity, self.pdbPath)
                    WT_output = read_pdb_to_dataframe(WT_entity, self.pdbPath)

                    if spatial_graph:
                        g, extra_g = self.get_geome_features(output, spatial_graph,
                                                           MT)
                        with open(pickle_path, 'wb') as file:
                            pickle.dump((g, extra_g), file)        
                    else:
                        g = self.get_geome_features(output, spatial_graph,
                                                   MT, name=entity)
                        WT_g = self.get_geome_features(WT_output, spatial_graph,
                                                   WT, name=entity)
                    if g and WT_g: 
                        print(f'{filename} generated!')
                    else:
                         print('error',filename)
                return (g, WT_g)   
