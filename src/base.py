import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from seed import *
set_seed(42)

__all__ = [
    'EncoderLayer',
    'register_to_device',
    'register_loadtime_transform',
    'register_collate_func',
]


class EncoderLayer(nn.Module, ABC):
    _training_setup = {
        "collate_func": None, 
        "to_device_in_model": False, 
        "loadtime_transform": False
    }

    def __init__(self):
        super(EncoderLayer, self).__init__()

    @abstractmethod
    def get_output_shape(self):
        """This should be overridden by all subclasses to return the output shape based on instance configurations."""
        pass

    @classmethod
    def training_setup(cls):
        """Return the training setup configuration specific to the class."""
        return cls._training_setup

    @staticmethod
    def default_config(task, method):
        """Return the default configuration settings for the encoder layer."""
        return {}


def create_training_setup_decorator(key):
    """Creates a decorator factory for setting a specified training setup key with a user-provided value at the class level."""
    def decorator_factory(value):
        def decorator(cls):
            if '_training_setup' not in cls.__dict__:
                cls._training_setup = cls._training_setup.copy()
            cls._training_setup[key] = value
            return cls
        return decorator
    return decorator_factory

register_to_device = create_training_setup_decorator('to_device_in_model')
register_loadtime_transform = create_training_setup_decorator('loadtime_transform')
register_collate_func = create_training_setup_decorator('collate_func')

class InteractionLayer(nn.Module, ABC):

    def __init__(self):
        super(InteractionLayer, self).__init__()

    @abstractmethod
    def get_output_shape(self):
        """This should be overridden by all subclasses to return the output shape based on instance configurations."""
        pass

    @staticmethod
    def default_config(method):
        """Return the default configuration settings for the encoder layer."""
        return {}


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

