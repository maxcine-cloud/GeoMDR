import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim
from torch.utils.data import DataLoader,WeightedRandomSampler,Sampler
from sklearn.metrics import roc_curve
from sklearn.metrics import precision_recall_curve

import pandas as pd
import os
from abc import ABC, abstractmethod
from functools import partial

from metrics import Evaluator
from data_load import processed_Dataset
from data_load import get_collate
import numpy as np

from tqdm import tqdm
from seed import *
set_seed(42)

class RatioSampler(Sampler):
    def __init__(self, y, batch_size):
        y = torch.as_tensor(y)
        self.batch_size = batch_size

        pos_idx = torch.where(y == 1)[0]
        neg_idx = torch.where(y == 0)[0]
        total_pos, total_neg = len(pos_idx), len(neg_idx)

        pos_ratio = total_pos / (total_pos + total_neg)
        
        self.pos_per_batch = max(1, round(batch_size * pos_ratio))
        self.neg_per_batch = batch_size - self.pos_per_batch
        self.neg_per_batch = max(1, self.neg_per_batch)

        n_full = min(total_pos // self.pos_per_batch,
                     total_neg // self.neg_per_batch)
        
        self.batches = []
        for i in range(n_full):
            p = pos_idx[i*self.pos_per_batch : (i+1)*self.pos_per_batch]
            n = neg_idx[i*self.neg_per_batch : (i+1)*self.neg_per_batch]
            batch = torch.cat([p, n])[torch.randperm(batch_size)]
            self.batches.append(batch)

        tail_p = pos_idx[n_full*self.pos_per_batch : ]
        tail_n = neg_idx[n_full*self.neg_per_batch : ]
        if len(tail_p) or len(tail_n):
            tail_batch = torch.cat([tail_p, tail_n])
            tail_batch = tail_batch[torch.randperm(len(tail_batch))]
            self.batches.append(tail_batch)

        self.num_samples = sum(len(b) for b in self.batches)

    def __iter__(self):
        for i in torch.randperm(len(self.batches)):
            yield from self.batches[i].tolist()

    def __len__(self):
        return self.num_samples
    
class BaseTrainer(ABC):
    def __init__(self, init, task, device='cpu', epochs=100, lr=0.001, batch_size=256,
                 num_workers=0, scheduler=None, early_stopping=None, patience=10, checkpoint_dir=None, metrics_dir=None, test_metrics=None, weight_decay=0.0, val_metrics = None):
        """
        Initializes the BaseTrainer class.

        Args:
            BE: BioEncoder object containing the model and encoders.
            device: Device to use for training (e.g., 'cpu' or 'cuda').
            epochs: Number of epochs to train.
            lr: Learning rate.
            batch_size: Batch size.
            num_workers: Number of workers for data loading.
            scheduler: Learning rate scheduler.
            early_stopping: Metric to use for early stopping.
            patience: Number of epochs with no improvement after which training will be stopped.
            checkpoint_dir: Directory to save the model checkpoints.
            metrics_dir: Directory to save the evaluation metrics.
            test_metrics: List of metrics to evaluate during testing.
        """
        self.device = device
        init.set_device(self.device)
        self.model = init.get_model().to(self.device)
        # self.model = DataParallel(init.get_model(), device_ids=[0,1]).to(self.device)

        if device == 'cuda' and torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model, dim=0)


        self.encoders = init.get_encoders()
        self.early_stopping = early_stopping
        self.patience = patience
        self.checkpoint_dir = checkpoint_dir
        self.best_model_path = None

        self.evaluator = Evaluator()
        self.test_metrics = test_metrics if test_metrics else []
        self.metrics_dir = metrics_dir

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.epochs = epochs
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.scheduler = scheduler
        
        self.task = task
        self.encoder_input = None

        if val_metrics and not early_stopping:
            self.early_stopping = val_metrics
            self.patience = float('inf')

    @abstractmethod
    def post_process_output(self, output):
        """
        Post-processes the output of the model.

        Args:
            output: Output of the model.

        Returns:
            Processed output.
        """
        pass

    @abstractmethod
    def get_default_metrics(self):
        """
        Returns the default metrics for evaluation.

        Returns:
            List of default metrics.
        """
        pass



    def prepare_datasets(self, train_df, val_df, test_df):
        """
        Prepares the datasets for training, validation, and testing.

        Args:
            train_df: DataFrame for training data.
            val_df: DataFrame for validation data.
            test_df: DataFrame for testing data.

        Returns:
            Tuple of transformed datasets.
        """
        combined_df = self.combine_datasets(train_df, val_df, test_df)
        transformed_combined_df = self.transform_dataset(combined_df)
        
        return self.separate_datasets(transformed_combined_df)
     

    def combine_datasets(self, train_df, val_df, test_df):
        """
        Combines the training, validation, and testing DataFrames into a single DataFrame.

        Args:
            train_df: DataFrame for training data.
            val_df: DataFrame for validation data.
            test_df: DataFrame for testing data.

        Returns:
            Combined DataFrame.
        """
        train_df['dataset'] = 'train'
        val_df['dataset'] = 'val'
        test_df['dataset'] = 'test'
        
        return pd.concat([train_df, val_df, test_df], ignore_index=True)


    def separate_datasets(self, combined_df):
        """
        Separates the combined DataFrame back into training, validation, and testing DataFrames.

        Args:
            combined_df: Transformed combined DataFrame.

        Returns:
            Tuple of separated DataFrames.
        """
        train_df = combined_df[combined_df['dataset'] == 'train'].drop(columns=['dataset']).reset_index(drop=True)
        val_df = combined_df[combined_df['dataset'] == 'val'].drop(columns=['dataset']).reset_index(drop=True)
        test_df = combined_df[combined_df['dataset'] == 'test'].drop(columns=['dataset']).reset_index(drop=True)
        return train_df, val_df, test_df

    def transform_dataset(self, df):
        """
        Transforms the dataset by applying the encoders.

        Args:
            df: DataFrame to transform.

        Returns:
            Transformed DataFrame.
        """
        data_dict = {}
        if self.task == "MDR":
            input_map = {
                    'Drug': ["Drug"],
                    'Protein_ID': ["Protein_ID", "Mut_ID"],
                    'Protein': ["Protein", "Protein_mut"]
            }
            
            for idx, encoder in enumerate(self.encoders):
                
                input_type = encoder.input_type
                assert input_type in df.columns, f"Column for encoder's input type {input_type} not found in dataframe"
                
                if len(input_map[input_type]) == 1:
                    if encoder.model.training_setup()["loadtime_transform"]:
                        processed_data = encoder.transform(list(df[input_type]), mode="initial")
                        
                    else:
                        processed_data = encoder.transform(list(df[input_type]))
                    data_dict[f'Input_{idx}'] = processed_data
                    
                else:
                    if encoder.method=='GVP':
                        if encoder.model.training_setup()["loadtime_transform"]:
                            processed_data = encoder.transform(list(df[input_type]), mode="initial")
                            
                        else:
                            processed_data = encoder.transform(list(df[input_map[input_type][1]]),use=encoder.method)
                    
                            MT,WT= zip(*processed_data)
                            data_dict[f'Input_{idx}'] = list(WT)
                            data_dict[f'Input_{idx}_mt'] = list(MT)
                                        
                    elif encoder.method=='Subpocket': 
                        
                        if encoder.model.training_setup()["loadtime_transform"]:
                            processed_data = encoder.transform(list(df[input_type]), mode="initial")
                            
                        else:
                            processed_data = encoder.transform(list(df[input_map[input_type][0]]),use=encoder.method)
                            data_dict[f'Input_{idx}'] = [si[0] for si in processed_data]
                            tem = [si[1] for si in processed_data] 
                            processed_data = encoder.transform(list(df[input_map[input_type][1]]),use=encoder.method)
                            data_dict[f'Input_{idx}_mt'] = [si[0] for si in processed_data]
                            data_dict[f'wt_pindex'] = tem
                            data_dict[f'mt_pindex'] = [si[1] for si in processed_data]
                    else:
                        
                        if encoder.model.training_setup()["loadtime_transform"]:
                            processed_data = encoder.transform(list(df[input_type]), mode="initial")
                            
                        else:
                            processed_data = encoder.transform(list(df[input_map[input_type][0]]))
                            data_dict[f'Input_{idx}'] = processed_data
                            processed_data = encoder.transform(list(df[input_map[input_type][1]]))
                            data_dict[f'Input_{idx}_mt'] = processed_data
                            
        else:
            if self.encoder_input is None:
                if len(self.encoders) != 2:
                    raise ValueError("Please assign encoder_input when number of encoders > 2.")
            
                input_map = {
                    'Drug': ["Drug1", "Drug2"],
                    'Protein_ID': ["Protein1_ID", "Protein2_ID"],
                    'Protein': ["Protein1", "Protein2"]
                }

                self.encoder_input = []
                for idx, encoder in enumerate(self.encoders):
                    self.encoder_input.append(input_map[encoder.input_type][idx])

            for idx, encoder in enumerate(self.encoders):
                input_type = self.encoder_input[idx]
                assert input_type in df.columns, f"Column for encoder's input type {input_type} not found in dataframe"
                if encoder.model_training_setup["loadtime_transform"]:
                    processed_data = encoder.transform(list(df[input_type]), mode="initial")
                else:
                    processed_data = encoder.transform(list(df[input_type]))
                data_dict[f'Input_{idx}'] = processed_data

        data_dict['Y'] = df['Y']
        data_dict['dataset'] = df['dataset']
        return pd.DataFrame(data_dict)

    def to_device(self, *inputs_and_label):
        """
        Moves inputs and labels to the specified device.

        Args:
            inputs_and_label: Inputs and labels to move.

        Returns:
            Tuple of inputs and labels moved to the device.
        """
        inputs_and_label = list(inputs_and_label)
        
        for idx, encoder in enumerate(self.encoders):
            if not encoder.model.training_setup()["to_device_in_model"]:
                inputs_and_label[idx] = inputs_and_label[idx].float().to(self.device)
                
        inputs_and_label[-1] = torch.from_numpy(np.array(inputs_and_label[-1])).float().to(self.device)
        
        return tuple(inputs_and_label)
        
    def seed_worker(worker_id):
        import random, numpy as np, torch
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        
    def create_loader(self, dataframe, shuffle=False, need_sampler=False):
        """
        Creates a DataLoader for the dataset.

        Args:
            dataframe: DataFrame to load.
            shuffle: Whether to shuffle the data.

        Returns:
            DataLoader for the dataset.
        """
        data = processed_Dataset(dataframe, self.encoders)
        
        params = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'drop_last': False,
            'worker_init_fn': self.seed_worker,
            'generator': torch.Generator().manual_seed(42)
        }
        
        collate_funcs = [encoder.model.training_setup()["collate_func"] for encoder in self.encoders]
        if collate_funcs:
            params['collate_fn'] = partial(get_collate, collate_func=collate_funcs)
            
        if need_sampler:
            sampler = RatioSampler(dataframe['Y'].values, batch_size=self.batch_size)
            return DataLoader(data, sampler=sampler, **params)
        else:
            return DataLoader(data, shuffle=shuffle, **params)


    def train(self, train_df, val_df=None, threshold = None, flag=0):
        """
        Trains the model.

        Args:
            train_df: DataFrame for training data.
            val_df: DataFrame for validation data.
        """

        early_stopping_metric = self.early_stopping
        print("Start training...")
        train_loader = self.create_loader(train_df, need_sampler=True)
        val_loader = self.create_loader(val_df) if val_df is not None else None
        
        best_val_metric = float('-inf') if Evaluator.get_mode(early_stopping_metric) == 'max' else float('inf')
        epochs_no_improve = 0
        all_epochs_loss=[]

        for epoch in range(self.epochs):
            train_loss = self.train_one_epoch(train_loader, epoch)
            if val_loader:
                val_loss, val_labels, val_predictions = self.inference(val_loader)
                print(f'Epoch: {epoch} \tValidation Loss: {val_loss:.6f}')
                
                if early_stopping_metric:
                    if(early_stopping_metric == "loss"):
                        val_metric = val_loss
                    else:
                        if threshold is None:
                            threshold = self.get_auto_threshold_optional(val_labels, val_predictions, metrics = [early_stopping_metric])
                        val_metric = self.evaluator(early_stopping_metric, val_labels, val_predictions, threshold)
                        print(f'Epoch: {epoch} \tValidation {early_stopping_metric}: {val_metric:.4f}')
                        
                    improved = (val_metric > best_val_metric) if Evaluator.get_mode(early_stopping_metric) == 'max' else (val_metric < best_val_metric)
                    
                    if improved:
                        best_val_metric = val_metric
                        epochs_no_improve = 0
                        if self.checkpoint_dir:
                            if not os.path.exists(self.checkpoint_dir):
                                os.makedirs(self.checkpoint_dir)
                            self.best_model_path = os.path.join(self.checkpoint_dir, f'model_{str(flag)}_epoch_{epoch}.pt')
                            torch.save(self.model.state_dict(), self.best_model_path)
                    else:
                        epochs_no_improve += 1
                        if self.early_stopping and epochs_no_improve == self.patience:
                            print(f'Early stopping triggered after {epoch} epochs.')
                            break
                        
                all_epochs_loss.append((train_loss,val_loss))
                
            else:
                all_epochs_loss.append((train_loss,0.0))
                
                
            if self.scheduler is not None:
                self.scheduler.step()
                


    def train_one_epoch(self, train_loader, epoch):
        """
        Trains the model for one epoch.

        Args:
            train_loader: DataLoader for training data.
            epoch: Current epoch number.
        """
        self.model.train()
        train_loss = 0
        total_samples = 0
        

        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f'Epoch {epoch}', unit='batch')
        
        for batch_idx, (*inputs, label) in progress_bar:
            inputs_and_label = self.to_device(*inputs, label)
            self.optimizer.zero_grad()
            output = self.model(*inputs_and_label[:-1]).float().squeeze(1)

            n_pos = inputs_and_label[-1].sum().clamp_min(1)
            n_neg = (inputs_and_label[-1] == 0).sum().clamp_min(1)


            loss = self.criterion(output, inputs_and_label[-1], n_pos, n_neg)
            
            loss.backward()
            self.optimizer.step()
            batch_size = inputs_and_label[-1].size(0)
            train_loss += loss.item() * batch_size
            total_samples += batch_size
            progress_bar.set_postfix({'loss': train_loss / total_samples})
        
        train_loss /= total_samples
        print(f'Epoch: {epoch} \tTraining Loss: {train_loss:.6f}')
        
        return train_loss


    def inference(self, loader):
        """
        Performs inference on the data.

        Args:
            loader: DataLoader for the data.

        Returns:
            Tuple of total loss, all labels, and all predictions.
        """
        self.model.eval()
        total_loss = 0
        all_labels = []
        all_predictions = []
        
        with torch.no_grad():
            for *inputs, label in loader:
                inputs_and_label = self.to_device(*inputs, label)
                output = self.model(*inputs_and_label[:-1]).float().squeeze(1)

                n_pos = inputs_and_label[-1].sum().clamp_min(1)
                n_neg = (inputs_and_label[-1] == 0).sum().clamp_min(1)

                
                loss = self.criterion(output, inputs_and_label[-1], n_pos, n_neg)

                total_loss += loss.item() * inputs_and_label[-1].size(0)
                predictions = self.post_process_output(output)
                all_labels.extend(label.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                
        total_loss /= len(loader.dataset)
        return total_loss, all_labels, all_predictions

    def test(self, test_df, threshold = None, ways = 'w', part='test',best_model_path='',savepred=False, res_pd=''):
        """
        Tests the model.

        Args:
            test_df: DataFrame for testing data.
        """
        test_loader = self.create_loader(test_df)
        
        if self.best_model_path:
            self.model.load_state_dict(torch.load(self.best_model_path))
        else:
            self.model.load_state_dict(torch.load(best_model_path))
            self.best_model_path = best_model_path

        print("Start testing...")
        print("loading best model:", self.best_model_path)
        
        test_loss, all_labels, all_predictions = self.inference(test_loader)
        metrics_to_evaluate = self.test_metrics if self.test_metrics else self.get_default_metrics()  
        
        if threshold is None:
            threshold = self.get_auto_threshold_optional(all_labels, all_predictions, metrics = metrics_to_evaluate)
        if savepred:
            self.sava_preds(all_labels, all_predictions,threshold,res_pd)
            
        test_metrics = {"loss": test_loss}
        
        for metric in metrics_to_evaluate: 
            test_metrics[metric] = self.evaluator(metric, all_labels, all_predictions, threshold)
            
        self.save_or_print_metrics2(test_metrics, ways, part)

        for metric, value in test_metrics.items():
            print(f'{metric}: {value:.6f}',end='\t')
        

        return threshold

            
                
    def sava_preds(self, all_labels, all_predictions, threshold, res_pd):

            threshold = 0.5 if threshold is None else threshold
            y_pred = [1 if i > threshold else 0 for i in all_predictions]
            
            res_pd['Label'] = all_labels
            res_pd['Pred_'+str(threshold)] = y_pred
            res_pd['Prob'] = all_predictions
            res_pd.to_csv(self.metrics_dir+'/GeoMDR_predScore.txt',sep='\t',header=True,index=False)


    def save_or_print_metrics(self, metrics):
        """
        Saves or prints the evaluation metrics.

        Args:
            metrics: Dictionary of evaluation metrics.
        """
        if self.metrics_dir:
            
            if not os.path.exists(self.metrics_dir):
                os.makedirs(self.metrics_dir)
            with open(os.path.join(self.metrics_dir, 'test_metrics.txt'), 'w') as f:
                for metric, value in metrics.items():
                    f.write(f'{metric}: {value:.6f}\n')
                    
        else:
            
            for metric, value in metrics.items():
                print(f'{metric}: {value:.6f}')


    def save_or_print_metrics2(self, metrics, ways = 'w', part='test'):
        """
        Saves or prints the evaluation metrics.

        Args:
            metrics: Dictionary of evaluation metrics.
        """
        if self.metrics_dir:
            
            if not os.path.exists(self.metrics_dir):
                os.makedirs(self.metrics_dir)
                
            with open(os.path.join(self.metrics_dir, part+'_metrics.txt'), ways) as f:
                
                for metric in ['loss','accuracy','precision','recall','specificity','bacc','mcc','f1','roc-auc','pr-auc']:
                    if metric == 'pr-auc':
                        f.write(f'{metrics.get(metric, "N/A"):.6f}')
                    else:
                        f.write(f'{metrics.get(metric, "N/A"):.6f}\t')
                f.write(f'\n')
                
        else:
            for metric, value in metrics.items():
                print(f'{metric}: {value:.6f}')          
         
                      
    def save_model(self, path):
        """
        Saves the model to the specified path.

        Args:
            path (str): The path where the model will be saved.
        """
        torch.save(self.model.state_dict(), path)

    def cv_metrics(self):
        
        metrics_file = os.path.join(self.metrics_dir, 'cv_metrics.txt')
        
        res = np.loadtxt(metrics_file,delimiter='\t')
        
        metrics_to_evaluate = ['loss','accuracy','precision','recall','specificity','bacc','mcc','f1','roc-auc','pr-auc']
        
        all_metric=self.evaluator.cal_mean_var(res,metrics_to_evaluate)
        
        all_metric.to_csv(metrics_file,mode='a',header=False,index=False,sep='\t') 
        
class BalancedBCELoss(nn.Module):
    
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        assert reduction in {"mean", "sum", "none"}
        self.reduction = reduction
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor, n_pos: int, n_neg: int ) -> torch.Tensor:
        logits = logits.flatten()
        targets = targets.flatten().float()
        
        alpha_t = (n_neg / (n_pos + n_neg)) * targets + (n_pos / (n_pos + n_neg)) * (1 - targets)
        loss = -alpha_t * (targets * F.logsigmoid(logits) +(1 - targets) * F.logsigmoid(-logits))
        
        if self.reduction == "mean":
            return loss.mean()
        
        elif self.reduction == "sum":
            return loss.sum()
        
        else: 
            return loss
        
class BinaryTrainer(BaseTrainer):
    def __init__(self, BE, task, device='cpu', epochs=100, lr=0.001, batch_size=256,
                 num_workers=0, scheduler=None, early_stopping=False, patience=10, checkpoint_dir=None, metrics_dir=None, auto_threshold= None, test_metrics=None, weight_decay=0.0):
        super().__init__(BE, task, device, epochs, lr, batch_size, num_workers, scheduler, early_stopping, patience, checkpoint_dir, metrics_dir, test_metrics,weight_decay)

        self.criterion = BalancedBCELoss()

        self.auto_thresold = auto_threshold

    def post_process_output(self, output):
        return torch.sigmoid(output)
        
    def get_auto_threshold_optional(self, labels, predictions, metrics):
                
        if any(m in ("precision", "recall", "f1", "accuracy") for m in metrics):
            
            if self.auto_thresold == "max-f1":
                y_true = np.asarray(labels)
                y_score = np.asarray(predictions)              
                precision, recall, thresholds = precision_recall_curve(y_true, y_score) 
                denom = precision + recall
                f1 = np.where(denom == 0, 0, 2 * precision * recall / denom)
                best = np.argmax(f1) 
                
                if best == len(thresholds):
                    best = -1
                return thresholds[best]
            
            return 0.5
        
        return None


    def get_default_metrics(self):
        return ["roc-auc", "accuracy", "precision", "recall", "f1"]
    
     