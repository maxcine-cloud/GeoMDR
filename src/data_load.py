import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import copy
from seed import *
set_seed(42)
seed=42

def load_data(path):
    data = load_helper(path)
    drug_name = data[0]
    drugs = data[1]
    targets = data[2]
    label = data[3]
    ids = data[4]
    ids_mut = data[5]
    mut_targets = data[6]
    part = data[7]
    label = [float(i) for i in label] 
    
    df_data = {
        'Drug': drugs,
        'Protein': targets,
        'Y': label, 
        "Protein_ID": ids,
        'Protein_mut': mut_targets,
        'Mut_ID':ids_mut,
        "Part":part,
        "Drug_name":drug_name
        }
    
    df = pd.DataFrame(df_data)
    
    return df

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

def get_collate(x, collate_func):

    transposed_x = list(zip(*x))
    collated_data=[]
    
    collate_funcs=[collate_func[0], collate_func[1], collate_func[1], collate_func[2], collate_func[2]]
    collated_data = [func(data) if func is not None else torch.tensor(np.array(data)) for func, data in zip(collate_funcs, transposed_x[:5])]
    
    collated_data.append([torch.tensor(np.array(pair)) for pair in transposed_x[5]])
    collated_data.append([torch.tensor(np.array(pair)) for pair in transposed_x[6]])
    collated_data.append(torch.tensor(np.array(transposed_x[7])))
    
    return collated_data

def stratified_split(df, label_col='label', val_size=0.1, random_state=42):
    trainn=df[df['Part'] =='train&val']
    testnn=df[df['Part'] !='train&val']
    
    X = trainn.drop(columns=[label_col]) 
    y = trainn[label_col]            
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=val_size,
        stratify=y,             
        random_state=random_state
    )

    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    val_df   = pd.concat([X_val, y_val], axis=1).reset_index(drop=True)
    
    return train_df, val_df,testnn

def stratified_split_811(df, label_col='Y', random_state=42):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=0.1,
        stratify=y,
        random_state=random_state
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=1/9,             
        stratify=y_train_val,
        random_state=random_state
    )
    
    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    val_df   = pd.concat([X_val,   y_val],   axis=1).reset_index(drop=True)
    test_df  = pd.concat([X_test,  y_test],  axis=1).reset_index(drop=True)
    
    return train_df, val_df, test_df
 
def stratified_split_8112(df, label_col='Y', random_state=42):

    #df = df.sample(frac=1, random_state=random_state, ignore_index=True)
    train_ind=df[df['Part']=='train']
    val_ind=df[df['Part']=='val']
    test_ind=df[df['Part']=='test']    
    
    X_train = train_ind.drop(columns=[label_col])
    y_train = train_ind[label_col]

    X_val = val_ind.drop(columns=[label_col])
    y_val = val_ind[label_col]
    
    X_test = test_ind.drop(columns=[label_col])
    y_test = test_ind[label_col]
    
    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    val_df   = pd.concat([X_val,   y_val],   axis=1).reset_index(drop=True)
    test_df  = pd.concat([X_test,  y_test],  axis=1).reset_index(drop=True)

    return train_df, val_df, test_df
    
def stratified_split_fold(df, label_col='Y', random_state=42):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=0.1,
        stratify=y,
        random_state=random_state
    )

    train_val_df = pd.concat([X_train_val, y_train_val], axis=1).reset_index(drop=True)
    test_df  = pd.concat([X_test,  y_test],  axis=1).reset_index(drop=True)
    
    return train_val_df, test_df
       
class processed_Dataset(Dataset):
    def __init__(self, df, encoders):
        self.features = df.iloc[:, :-1].values
        self.labels = df.iloc[:, -1].values
        self.encoders = encoders

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        row_features = copy.deepcopy(self.features[index])
        label = self.labels[index]
        for i, encoder in enumerate(self.encoders):
            if encoder.model_training_setup["loadtime_transform"]:
                row_features[i] = encoder.featurizer(row_features[i], mode="loadtime")
        return (*row_features, label)

