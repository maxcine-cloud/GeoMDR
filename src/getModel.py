import torch.nn as nn
import torch
import numpy as np
from base import EncoderLayer
from seed import *
set_seed(42)

class getModel(nn.Module):
    """
    A neural network model that dynamically constructs a computation graph based on provided nodes.
    
    The model supports complex interactions and workflows by structuring itself according to
    a layered topological sort of the provided nodes. This allows for flexible, modular construction
    of neural network architectures that may include diverse processing layers and interactions.

    Attributes:
        nodes (list): A list of nodes, where each node represents an encapsulated computation unit.
        layers (list): Processed nodes arranged in sequential layers according to dependencies.
        input_indices_sequence (list): Indices mapping inputs of each node to outputs of previous nodes.
    """
    def __init__(self, nodes):
        super(getModel, self).__init__()
        self.nodes = nodes
        self.layers, self.input_indices_sequence = self.layered_topological_sort()

        for i, node in enumerate(self.nodes):
            model = node.get_model()
            if model is not None and isinstance(model, (nn.Module, EncoderLayer)):
                setattr(self, f"module_{i}", model)

        
        self.net = nn.Sequential(
                nn.Linear(128*2*3, 128*2),
                nn.ReLU(),        
                nn.Linear(128*2, 1),
                )

    def layered_topological_sort(self):
        layers = []
        processed = set()
        input_indices_sequence = []

        current_layer = [node for node in self.nodes if node.is_root()]
        input_indices_sequence.append([[node.get_root_idx()] for node in current_layer])
        indices = {}
        processed.update(current_layer)
        current_index = len(input_indices_sequence[0])
        while current_layer:
            layers.append(current_layer)
            layer_input_indices = []
            next_layer = []

            for node in current_layer:
                indices[node] = current_index
                current_index += 1

            for node in self.nodes:
                if node not in processed and all(parent in processed for parent in node.get_parents()):
                    layer_input_indices.append([indices[parent] for parent in node.get_parents()])
                    next_layer.append(node)
            input_indices_sequence.append(layer_input_indices)
            processed.update(next_layer)
            current_layer = next_layer

        return layers, input_indices_sequence

    def sub_module_train(self,current_outputs, pindex ):
        for layer, layer_input_indices in zip(self.layers, self.input_indices_sequence):
            next_outputs = []
            for node, input_indices in zip(layer, layer_input_indices):
                inputs = [current_outputs[index] for index in input_indices]
                if input_indices == [5,3]:
                    inputs.append(pindex)
                if len(inputs) == 1:
                    if isinstance(inputs[0], tuple):
                        next_outputs.append(node.get_model()(*inputs[0]))
                    else:
                        next_outputs.append(node.get_model()(inputs[0]))
                else:
                    next_outputs.append(node.get_model()(*inputs))
            current_outputs.extend(next_outputs)
        return current_outputs[-1]
    
    def forward(self, *x):
        puts=list(x)
        
        current_outputs = [puts[0],puts[1],puts[3]]
        mut_outputs = [puts[0],puts[2],puts[4]]
        
        wt_pindex = puts[5]
        mt_pindex = puts[6]
        
        current_output = self.sub_module_train(current_outputs, wt_pindex)
        mut_output = self.sub_module_train(mut_outputs, mt_pindex)
        
        wt_prot, wt_pock = current_output.chunk(2, dim=1) 
        mut_prot, mut_pock = mut_output.chunk(2, dim=1)
        
        diff_prot=mut_prot- wt_prot
        diff_pock =mut_pock-wt_pock

        stack = torch.stack([wt_prot, diff_prot,mut_prot, wt_pock, diff_pock,mut_pock], dim=1)
        stack=stack.view(-1, current_output.shape[1]*3)
        
        pred = self.net(stack)
   
        return pred