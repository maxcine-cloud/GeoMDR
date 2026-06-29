from encode import *
from gcn import *
from protein_featurizer import *
from drug_featurizer import DrugChemBertGNNFeaturizer
from pocket import *
from GVPLayer import *
from getModel import *
import inspect
from collections import OrderedDict
from seed import *
set_seed(42)

def process_configs(model_class, featurizer_class, config):
    model_args = inspect.signature(model_class.__init__).parameters
    featurizer_args = inspect.signature(featurizer_class.__init__).parameters
    
    model_params = {k: v for k, v in config.items() if k in model_args}
    featurizer_params = {k: v for k, v in config.items() if k in featurizer_args}
    
    return model_params, featurizer_params

def init_method(method, user_config, type, custom_method = None):
        methods = {
            "drug": {
                "GCN_Chemberta": (DGL_GCN_Chemberta, DrugChemBertGNNFeaturizer)
            },
                "prot_3d": {
                    "GCN": (DGL_GCN, ProteinGraphFeaturizer),
                    "GCN_ESM": (DGL_GCN, ProteinGraphESMFeaturizer),
                    "Subpocket":(TAG, SubpocketFeaturizer), 
                    "GVP":(ProteinGVP, ProteinGraphESMFeaturizer), 
                }
            }
        model_class, featurizer_class = custom_method[type].get(method, (None, None))
        model_class, featurizer_class = methods[type].get(method, (None, None))
        model_config, featurizer_config = process_configs(model_class, featurizer_class, user_config)

        model_config = {**model_class.default_config(type, method), **model_config}

        return model_class(**model_config), featurizer_class(**featurizer_config), model_class.training_setup()


class DrugEncoder(EncoderNode):
    """ Specific encoder for drug data. """
    def __init__(self, method, pickle_dir=None, use_hash = True, custom_method = None, **config):
        super().__init__(method, pickle_dir, use_hash, **config)
        self.input_type = 'Drug'
        self.model, self.featurizer, self.model_training_setup = init_method(self.method, config, "drug", custom_method)


class ProteinSEQEncoder(EncoderNode):
    """ Specific encoder for protein sequence data. """
    def __init__(self, method, pickle_dir=None, use_hash = False, custom_method = None, **config):
        super().__init__(method, pickle_dir, use_hash, **config)
        self.input_type = 'Protein'
        self.model, self.featurizer, self.model_training_setup = init_method(self.method, config, "prot_seq", custom_method)


class ProteinPDBEncoder(EncoderNode):
    """ Specific encoder for protein 3D structure data. """
    def __init__(self, method, pickle_dir=None, use_hash = False, custom_method = None, **config):
        super().__init__(method, pickle_dir, use_hash, **config)
        self.input_type = 'Protein_ID'
        self.model, self.featurizer, self.model_training_setup = init_method(self.method, config, "prot_3d", custom_method)

class Init:


    DRUG = "Drug"
    PROT_SEQ = "Protein"
    PROT_3D = "Protein_ID"

    def __init__(self):
        self.nodes = []
        self.encoders_dic = OrderedDict()
        self.encoder_factory = {
            "Drug": DrugEncoder,
            "Protein": ProteinSEQEncoder,
            "Protein_ID": ProteinPDBEncoder
        }
        self.model = None
        self.custom_method = {
            "drug" : {}, 
            "prot_seq": {},
            "prot_3d":{}
        }

    def register_method(self, type, method_name, encoder_layer_class, featurizer_class):
        self.custom_method[type][method_name] = (encoder_layer_class, featurizer_class)

    def init_drug_encoder(self, model, pickle_dir = None, use_hash = False, **config):
        """Initializes a drug encoder and registers it under the drug category."""
        return self.init_encoder('Drug', model, pickle_dir, use_hash, self.custom_method, **config)

    def init_prot_encoder(self, model, pdb=False, pickle_dir = None, use_hash = False, **config):
        """Initializes a protein encoder and registers it. Chooses between sequence or PDB based on the pdb flag."""        
        if pdb:
            return self.init_encoder('Protein_ID', model, pickle_dir, use_hash, self.custom_method, **config)
        return self.init_encoder('Protein', model, pickle_dir, use_hash, self.custom_method, **config)

    def init_encoder(self, encoder_type, model, pickle_dir = None, use_hash = False, custom_method = None, **config):
        """Instantiates an encoder of the specified type."""
        encoder = self.encoder_factory[encoder_type](model, pickle_dir, use_hash, custom_method, **config)
        encoder_node = NodeWrapper(model=encoder.get_model(), root_idx=len(self.encoders_dic),
                              output_shape=encoder.get_output_shape())
        self.nodes.append(encoder_node)
        self.encoders_dic[encoder] = encoder_node
        return encoder

    def set_interaction(self, nodes, method, **config):
        """Sets up and registers a specified interaction method among provided nodes."""
        if not isinstance(nodes, list):
            nodes = [nodes]
        if(method == "cat"):
            return self.cat(nodes, **config)
        nodes = [self.encoders_dic[node] if isinstance(node, EncoderNode) else node for node in nodes]
        inter_model = InteractionNode(nodes, method, **config)
        inter_node = NodeWrapper(parents=nodes, model=inter_model, output_shape=inter_model.get_output_shape())
        self.nodes.append(inter_node)
        return inter_node

    def cat(self, nodes, **config):
        """Creates a concatenation node that combines outputs of the provided nodes and registers it."""
        return self._create_composite_node(ConcatNode, nodes, **config)

    def _create_composite_node(self, node_class, nodes, **config):
        """
        Creates and registers a composite node, which combines multiple nodes.
        
        Args:
            node_class (class): The class of the node to create, e.g., ConcatNode, StackNode.
            nodes (list): List of nodes to combine.
            **config: Additional configuration parameters for the node class.
            
        Returns:
            NodeWrapper: A wrapped node instance representing the composite node.
        """
        nodes = [self.encoders_dic[node] if isinstance(node, EncoderNode) else node for node in nodes]
        composite_node = node_class(nodes, **config)
        composite_node_wrapper = NodeWrapper(parents=nodes, model=composite_node, output_shape=composite_node.get_output_shape())
        self.nodes.append(composite_node_wrapper)
        return composite_node_wrapper
    

    def _create_single_node(self, node_class, node, **config):
        """
        Creates and registers a single operation node, which applies a transformation to one node's output.
        
        Args:
            node_class (class): The class of the node to create, e.g., FlattenNode, PoolingNode.
            node (Node or EncoderNode): The node to apply the transformation.
            **config: Additional configuration parameters for the node class.
            
        Returns:
            NodeWrapper: A wrapped node instance representing the operation node.
        """
        node = self.encoders_dic[node] if isinstance(node, EncoderNode) else node
        operation_node = node_class(node, **config)
        operation_node_wrapper = NodeWrapper(parents=[node], model=operation_node, output_shape=operation_node.get_output_shape())
        self.nodes.append(operation_node_wrapper)
        return operation_node_wrapper
    

    def build_model(self):
        self.model = getModel(self.nodes)

    def get_encoders(self):
        return list(self.encoders_dic.keys())

    def get_model(self):
        return self.model

    def set_device(self, device):
        encoders = self.get_encoders()
        for encoder in encoders:
            if encoder.model.training_setup()["to_device_in_model"]:
                encoder.model.device = device

    def clear(self):
        """
        Clears the internal state of the FlexMol instance, resetting all configurations.
        """
        self.nodes = []
        self.encoders_dic = OrderedDict()

        self.model = None
        self.custom_method = {
            "drug": {},
            "prot_seq": {},
            "prot_3d": {}
        }

class Featurizer:
    def __init__(self, data_dir = None):
        self.transform_modes = {
            'default': self.transform
        }
        self.data_dir = data_dir

    def __call__(self, x, mode="default", batch = False):
        """Apply the transformation to x using the specified mode."""
        transform_func = self.transform_modes.get(mode, self.transform_modes['default'])
        if batch:
            return self.transform_batch(x, mode)
        else:
            return transform_func(x)

    def transform(self, x):
        """Main transformation method."""
        raise NotImplementedError("Transform method needs to be implemented by the child class!")


    def transform_batch(self, x, mode): #x=['','',]
        """Default Batch transformation method."""
        transform_func = self.transform_modes.get(mode, self.transform_modes['default'])
        if isinstance(x[0], np.ndarray):
            items_as_tuples = [tuple(item) for item in x]
            unique_tuples = list(set(items_as_tuples))
            unique_transformed = [transform_func(tuple_item) for tuple_item in unique_tuples]
            mapping = dict(zip(unique_tuples, unique_transformed))
            return [mapping[tuple(item)] for item in x]
        else:
            unique_values = np.unique(x)
            unique_transformed = [transform_func(item) for item in unique_values]
            mapping = dict(zip(unique_values, unique_transformed))
            return [mapping[item] for item in x]
