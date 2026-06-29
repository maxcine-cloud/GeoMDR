import argparse
import os
import sys
from data_load import *
from init import *
from pipline import BinaryTrainer
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
import random
from seed import *
set_seed(42)
seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epoch = 40
patience = 7
lr = 0.0001
batch_size=32
    
def main():
    parser = argparse.ArgumentParser(description="Run the training and evaluation pipeline.")
    
    
    parser.add_argument('--task', type=str, choices=['data', 'data2'], help="Dataset to use (data or data2)", default='data')
    parser.add_argument('--dataset', type=str, help="Dataset type", default='S680')
    parser.add_argument('--data_split', type=str, help="Path to the dataset split", required=True)
    parser.add_argument('--pdb_dir', type=str, help="Path to the directory containing PDB files", required=True)
    parser.add_argument('--subpocket_dir', type=str, help="Path to the directory containing subpocket files", required=True)
    parser.add_argument('--metrics_dir', type=str, help="Path to save the metrics output", default='test_result/')
    parser.add_argument('--chemberta_pickles_dir', type=str, help="Path to save the chemberta pickles", default='./pickes/')
    parser.add_argument('--esm_pickes_dir', type=str, help="Path to save the esm pickles", default='./pickes/')
    parser.add_argument('--subpocket_pickles_dir', type=str, help="Path to save the subpocket pickles",default='./pickes/')
    parser.add_argument('--checkpoint_dir', type=str, help="Path to save the checkpoint",default='checkpoints/')

    args = parser.parse_args()


    data = load_data(args.data_split)

        
    if not os.path.exists(args.pdb_dir):
        raise FileNotFoundError(f"PDB directory not found at {args.pdb_dir}")
    print(f"Using PDB files from {args.pdb_dir}...")

    if not os.path.exists(args.subpocket_dir):
        raise FileNotFoundError(f"Subpocket directory not found at {args.subpocket_dir}")
    print(f"Using subpocket files from {args.subpocket_dir}...")

    if args.dataset == 'S680':
        epochlist=[4]
    elif args.dataset == 'S1472':
        epochlist=[22]
            
    flag = 0
    for fold in range(1):
        train, val, testnn = stratified_split_8112(data, label_col='Y', random_state=42)
        # train, val = stratified_split(trainn, label_col='Y', val_size=0.1, random_state=42)
        print(f'train:{len(train)},val:{len(val)},test:{len(testnn)}!')
        
        test_res = pd.DataFrame({
        "Mut_ID": testnn['Mut_ID'],
        "Drug": testnn['Drug_name']
            })
        
        init = Init()
        
        de = init.init_drug_encoder("GCN_Chemberta", pickle_dir = args.chemberta_pickles_dir, output_feats = 128) 
        
        pe = init.init_prot_encoder("GVP", pdb=True, data_dir = args.pdb_dir, pickle_dir = args.esm_pickes_dir, node_in_dim=(1311, 3), node_h_dim=(128, 8), edge_in_dim=(32, 1), edge_h_dim=(32, 1), drop_rate= 0.1)

        subpocket = init.init_prot_encoder("Subpocket", pdb=True, pdb_dir = args.pdb_dir, subpocket_dir = args.subpocket_dir,  pickle_dir = args.subpocket_pickles_dir)
        
        dp = init.set_interaction([subpocket, de], "hetero_attention")
        output = init.set_interaction([pe,dp], "cat")
        
        init.build_model()
        trainer = BinaryTrainer(init, task = "MDR", early_stopping="pr-auc", test_metrics=["roc-auc", "pr-auc", "precision", "recall",  "f1","accuracy",'specificity','bacc','mcc'],
                                device=device, epochs=epoch, patience=patience, lr=lr, batch_size=batch_size, auto_threshold = None, metrics_dir = args.metrics_dir, checkpoint_dir = args.checkpoint_dir, weight_decay = 1e-4)

        train, val, test = trainer.prepare_datasets(train_df=train, val_df=val, test_df=testnn) 
        best_model_path = os.path.join(args.checkpoint_dir, f'model_{str(flag)}_epoch_{epochlist[fold]}.pt')

        threshold = None
        if flag == 0:
            print(f'The best threshold is {threshold}!')
            trainer.test(test, threshold = threshold, ways='w', part='test',best_model_path=best_model_path, savepred=True,res_pd=test_res)
        else:
            trainer.test(val, threshold = threshold, ways='a', part='val', best_model_path=best_model_path)
            trainer.test(test, threshold = threshold, ways='a', part='test',best_model_path=best_model_path, savepred=True,res_pd=test_res)

        flag+=1
    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()

