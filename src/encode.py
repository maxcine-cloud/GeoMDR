import torch.nn as nn
import pickle
import hashlib
import torch
import os
import copy
from pathlib import Path
from getSubGraph import getGemoetric_Feature
from HANLayer import HANLayer
from seed import *
set_seed(42)

def init_inter_layer(method, parent_output_shapes, **config):
    methods = {
            "hetero_attention": HANLayer
    }

    inter_class = methods.get(method)
    if inter_class is None:
        raise ValueError(f"Unsupported method: {method}")
    method_config = {**inter_class.default_config(method), **config}

    if method == "pocket_attention":
        if len(parent_output_shapes) != 2:
            raise ValueError("Cross interaction requires exactly two parent nodes.")
        inter_layer = inter_class(**method_config)

    elif method == "hetero_attention":
        inter_layer = inter_class(**method_config)
        
    else:
        raise ValueError(f"Unknown method: {method}")


    output_shape = inter_layer.get_output_shape()
    if output_shape == "SAME_TO_PARENT":
        output_shape = parent_output_shapes[0]

    return inter_layer, output_shape


class NodeWrapper:

    def __init__(self, parents=[], children=[], model=None, root_idx=None,
                 output_shape=None):
        super(NodeWrapper, self).__init__()
        if not isinstance(parents, list):
            parents = [parents]
        if not isinstance(children, list):
            children = [children]
        self.parents = parents
        self.children = children
        self.model = model
        self.output_shape = output_shape
        self.root_idx = root_idx
        for parent in parents:
            parent.add_child(self)

    def add_parent(self, node):
        if node not in self.parents:
            self.parents.append(node)

    def add_child(self, node):
        if node not in self.children:
            self.children.append(node)

    def get_children(self):
        return self.children

    def get_parents(self):
        return self.parents

    def is_leaf(self):
        return len(self.children) == 0

    def is_root(self):
        return len(self.parents) == 0

    def get_model(self):
        return self.model

    def get_output_shape(self):
        return self.output_shape

    def get_root_idx(self):
        return self.root_idx


class EncoderNode:
    def __init__(self, method, pickle_dir=None, use_hash=False, **config):
        self.method = method
        self.featurizer = None
        self.model = None
        self.model_training_setup = None
        self.output_shape = None
        self.pickle_dir = pickle_dir
        self.use_hash = use_hash

        if 'data_dir' in config:
            config['data_dir'] = self.sanitize_path(config['data_dir'])
            self.data_dir = config['data_dir']
            
    def get_model(self):
        return self.model

    def get_featurizer(self):
        return self.featurizer

    def _generate_hash(self, text):
        """Generate a SHA-256 hash for the given text."""
        hash_object = hashlib.sha256(text.encode('utf-8'))
        return hash_object.hexdigest()

    def transform(self, entities, mode="default",use='protein'):
        if self.pickle_dir is not None:
            transformed_entities = []
            for entity in entities:
                transformed_entity = None
                entity_id = self._generate_hash(entity) if self.use_hash else entity
                if use == 'GVP':
                    pickle_path = os.path.join(self.pickle_dir, f'{entity_id}_geometric_pair.pkl')
                    if os.path.exists(pickle_path):
                        with open(pickle_path, 'rb') as file:
                            transformed_entity = pickle.load(file)
                    else: 
                        print(f'{entity_id}_geometric_pair.pkl','generating!')
                        fe = getGemoetric_Feature(self.pickle_dir,self.data_dir)
                        transformed_entity = fe.getgraph(entity)
                        with open(pickle_path, 'wb') as file:
                            pickle.dump(transformed_entity, file)
                            
                elif use == 'Subpocket': 
                    pickle_path = os.path.join(self.pickle_dir, f'{entity_id}_subpockets.pkl')

                    if os.path.exists(pickle_path):

                        with open(pickle_path, 'rb') as file:
                            transformed_entity = pickle.load(file)
                    else:
                        temp = copy.deepcopy(entity)
                        transformed_entity = self.featurizer(temp, mode)
                        
                        if not os.path.exists(self.pickle_dir):
                            os.makedirs(self.pickle_dir)

                        with open(pickle_path, 'wb') as file:
                            pickle.dump(transformed_entity, file)
                else:
                    if '/' in entity_id:
                        entity_id = entity_id.replace('/', '_')
                    if '\\' in entity_id:
                        entity_id = entity_id.replace('\\', '-')
                    tem_dir={
                        'CCCCCCCCCCCCCCCC(=O)N[C@@H](CCC(=O)NCCCC[C@@H](C(=O)N[C@@H](CCC(=O)O)C(=O)N[C@@H](CC1=CC=CC=C1)C(=O)N[C@@H]([C@@H](C)CC)C(=O)N[C@@H](C)C(=O)N[C@@H](CC2=CNC3=CC=CC=C32)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](C(C)C)C(=O)N[C@@H](CCCNC(=N)N)C(=O)NCC(=O)N[C@@H](CCCNC(=N)N)C(=O)NCC(=O)O)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](CCC(=O)N)NC(=O)CNC(=O)[C@H](CCC(=O)O)NC(=O)[C@H](CC(C)C)NC(=O)[C@H](CC4=CC=C(C=C4)O)NC(=O)[C@H](CO)NC(=O)[C@H](CO)NC(=O)[C@H](C(C)C)NC(=O)[C@H](CC(=O)O)NC(=O)[C@H](CO)NC(=O)[C@H]([C@@H](C)O)NC(=O)[C@H](CC5=CC=CC=C5)NC(=O)[C@H]([C@@H](C)O)NC(=O)CNC(=O)[C@H](CCC(=O)O)NC(=O)[C@H](C)NC(=O)[C@H](CC6=CN=CN6)N)C(=O)O': 'liraglutide'
                    }
                    if entity_id in tem_dir.keys():
                        entity_id = tem_dir[entity_id]
                    pickle_path = os.path.join(self.pickle_dir, f'{entity_id}.pkl')
                    if os.path.exists(pickle_path):
                        with open(pickle_path, 'rb') as file:
                            transformed_entity = pickle.load(file)
                    else:
                        temp = copy.deepcopy(entity)
                        print(entity)
                        transformed_entity = self.featurizer(temp, mode)
                        
                        if not os.path.exists(self.pickle_dir):
                            os.makedirs(self.pickle_dir)
                        try:
                            with open(pickle_path, 'wb') as file:
                                pickle.dump(transformed_entity, file)
                        except Exception as e:
                            print(f"pickle_path no cache: {str(e)}")
                transformed_entities.append(transformed_entity)

            return transformed_entities
        else:
            temp = copy.deepcopy(entities)
            return self.featurizer(temp, mode, batch = True)

    def get_output_shape(self):
        return self.model.get_output_shape()
    
    def sanitize_path(self, path):
        if not path.endswith('/'):
            path += '/'
        p = Path(path)
        if not p.exists() or not p.is_dir():
            raise ValueError(f"The path {path} does not exist or is not a directory.")
        return str(p)


class InteractionNode(nn.Module):
    def __init__(self, nodes, method, head=None, mlp_hidden_layers=None, **config):
        super().__init__()
        self.method = method
        parent_output_shapes = [node.get_output_shape() for node in nodes]
        parent_output_shapes = [(1, shape) if isinstance(shape, int) else shape for shape in parent_output_shapes]
        self.inter_layer, self.output_shape = init_inter_layer(method, parent_output_shapes, **config)
        self.mlp = self.setup_mlp(head, mlp_hidden_layers) if head else None


    def setup_mlp(self, head, mlp_hidden_layers):
        input_dim = self.output_shape
        if mlp_hidden_layers is None:
            mlp_hidden_layers = [512, 264, 128]
        mlp_layers = []
        for i, hidden_dim in enumerate(mlp_hidden_layers):
            mlp_layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            mlp_layers.append(nn.BatchNorm1d(hidden_dim))
            input_dim = hidden_dim
        mlp_layers.append(nn.Linear(input_dim, head))
        return nn.Sequential(*mlp_layers)

    def get_output_shape(self):
        return self.output_shape

    def forward(self, *encoded):
        out = torch.cat(encoded, dim=1) if self.method == "cat" else self.inter_layer(*encoded)
        return self.mlp(out) if self.mlp else out


class ConcatNode(nn.Module):
    def __init__(self, nodes):
        super().__init__()
        parent_output_shapes = [node.get_output_shape() for node in nodes]
        are_all_integers = all(isinstance(shape, int) for shape in parent_output_shapes)
        if(are_all_integers):
            self.dim = 1
            self.output_shape = sum(parent_output_shapes)
        else:
            self.dim = 2
            parent_output_shapes = [(1, shape) if isinstance(shape, int) else shape for shape in parent_output_shapes]
            if not all(shape[0] == parent_output_shapes[0][0] for shape in parent_output_shapes):
                raise ValueError("All tensors must have the same size in the first dimension")
            self.output_shape = (parent_output_shapes[0][0], sum(shape[1] for shape in parent_output_shapes))

    def get_output_shape(self):
        return self.output_shape

    def forward(self, *inputs):
        return torch.cat(inputs, dim=self.dim)
