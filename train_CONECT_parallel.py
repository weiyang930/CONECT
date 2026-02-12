from tempo.data_provider.data_factory import data_provider
from tempo.utils.tools import EarlyStopping, adjust_learning_rate, visual, vali, test, EarlyStopping_dist
from torch.utils.data import Subset
from tqdm import tqdm
from tempo.models.CONECT import CONECT
from tempo.models.TEMPO import TEMPO

from tempo.utils.m5_evaluation import WRMSSEEvaluator2,WRMSSEEvaluator
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from numpy.random import choice
import torch.distributed as dist
import pickle
import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

import argparse
import random
import sys

from omegaconf import OmegaConf

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.data.distributed import DistributedSampler

from tempo.data_provider.m5 import M5_Split

# def setup(rank, world_size):
#     dist.init_process_group("nccl", rank=rank, world_size=world_size)


# world_size = torch.cuda.device_count()

# # Call this function at the beginning of your script
# setup(rank, world_size)

def get_init_config(config_path=None):
    config = OmegaConf.load(config_path)
    return config

warnings.filterwarnings('ignore')

fix_seed = 2024
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)


def print_dataset_info(data, loader, name="Dataset", dataset="Data"):
    print(f"\n=== {name} Information ===")
    print(f"Number of samples: {len(data)}")
    print(f"Batch size: {loader.batch_size}")
    print(f"Number of batches: {len(loader)}")
    print(f"Datasets: {dataset}")
    
    
    for attr in ['features', 'targets', 'shape']:
        if hasattr(data, attr):
            print(f"{attr}: {getattr(data, attr)}")
    

    # for batch in loader:
    #     if isinstance(batch, (tuple, list)):
    #         print("\nFirst batch shapes:")
    #         for i, item in enumerate(batch):
    #             print(f"Item {i} shape: {item.shape if hasattr(item, 'shape') else 'N/A'}")
    #     else:
    #         print(f"\nFirst batch shape: {batch.shape if hasattr(batch, 'shape') else 'N/A'}")
    #     break

def prepare_data_loaders(args, config):
    """
    Prepare train, validation and test data loaders.
    
    Args:
        args: Arguments containing dataset configurations
        config: Configuration dictionary
    
    Returns:
        tuple: (train_data, train_loader, test_data, test_loader, val_data, val_loader)
    """
    
    train_datas = []
    val_datas = []
    min_sample_num = sys.maxsize
    
    # First pass to get validation data and minimum sample number
    for dataset_name in args.datasets.split(','):
        _update_args_from_config(args, config, dataset_name)
        
        train_data, train_loader = data_provider(args, 'train')

        # Few-shot sampling: Use only 10% of the training data
        few_shot_ratio = args.few_shot_ratio if hasattr(args, 'few_shot_ratio') else 1.0
        train_data = Subset(train_data, choice(len(train_data), int(len(train_data) * few_shot_ratio), replace=False))

        if dataset_name not in ['ETTh1', 'ETTh2', 'ILI', 'exchange', 'monash', "BitCoin", "Toy", "AULF"]:
            min_sample_num = min(min_sample_num, len(train_data))
            print("data=",dataset_name, " | num=",len(train_data))
    
    for dataset_name in args.eval_data.split(','):  
        _update_args_from_config(args, config, dataset_name)
        dist.barrier()
        val_data, val_loader = data_provider(args, 'val') 
        val_datas.append(val_data)

    # Second pass to prepare training data with proper sampling
    for dataset_name in args.datasets.split(','):
        _update_args_from_config(args, config, dataset_name)
        
        train_data, _ = data_provider(args, 'train')
        if dataset_name not in ['ETTh1', 'ETTh2', 'ILI', 'exchange', 'monash', "BitCoin", "Toy", "AULF"] and args.equal == 1:
            train_data = Subset(train_data, choice(len(train_data), min_sample_num))
            
        if args.equal == 1:
            if dataset_name == 'electricity' and args.electri_multiplier > 1:
                train_data = Subset(train_data, choice(len(train_data), 
                                  int(min_sample_num * args.electri_multiplier)))
            elif dataset_name == 'traffic' and args.traffic_multiplier > 1:
                train_data = Subset(train_data, choice(len(train_data),
                                  int(min_sample_num * args.traffic_multiplier)))
        train_datas.append(train_data)
    
    # Combine datasets if multiple exist
    if len(train_datas) > 1:
        train_data = _combine_datasets(train_datas)
        val_data = _combine_datasets(val_datas)

    train_sampler = DistributedSampler(train_data, shuffle=True, num_replicas=dist.get_world_size(), rank=dist.get_rank())
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, 
                             num_workers=args.num_workers, sampler=train_sampler, pin_memory=True)
    
    '''
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    next(iter(train_loader))'''
    
    val_sampler = DistributedSampler(val_data, shuffle=False, num_replicas=dist.get_world_size(), rank=dist.get_rank())
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size,
                             num_workers=args.num_workers, sampler=val_sampler, pin_memory=True)
    
    # Prepare test data
    _update_args_from_config(args, config, args.target_data)
    dist.barrier()
    test_data, test_loader = data_provider(args, 'test')

    print_dataset_info(train_data, train_loader, "Training Dataset", args.datasets)
    print_dataset_info(val_data, val_loader, "Validation Dataset", args.eval_data)
    print_dataset_info(test_data, test_loader, "Test Dataset", args.target_data)
    
    return train_data, train_loader, test_data, test_loader, val_data, val_loader, train_sampler, val_sampler

def _update_args_from_config(args, config, dataset_name):
    """Update args with dataset specific configurations"""
    dataset_config = config['datasets'][dataset_name]
    for key in ['data', 'root_path', 'data_path', 'data_name', 'features',
                'freq', 'target', 'embed', 'percent', 'lradj', 'target_num']:
        setattr(args, key, getattr(dataset_config, key))
    
    if args.freq == 0:
        args.freq = 'h'

def _combine_datasets(datasets):
    """Combine multiple datasets into one"""
    combined = datasets[0]
    for dataset in datasets[1:]:
        combined = torch.utils.data.ConcatDataset([combined, dataset])
    return combined




SEASONALITY_MAP = {
   "minutely": 1440,
   "10_minutes": 144,
   "half_hourly": 48,
   "hourly": 24,
   "daily": 7,
   "weekly": 1,
   "monthly": 12,
   "quarterly": 4,
   "yearly": 1
}



# torch.cuda.set_device(args.local_rank)
# device  = torch.device("cuda", args.local_rank)
# dist.init_process_group(backend='nccl')
# if dist.is_initialized():
#     rank = dist.get_rank()
# else:
#     rank = 0

def softplus(x, beta=1, threshold=20):
    return torch.where(x > threshold, x, (1 / beta) * torch.log1p(torch.exp(beta * x)))


class TweedieLoss(nn.Module):
    def __init__(self, p: float, reduction: str = 'mean'):
        """
        Tweedie Loss Function with torch.softplus applied to y_pred.

        Args:
            p (float): Tweedie index parameter (1 < p < 2 for zero-inflated data).
            reduction (str): Specifies the reduction to apply to the output:
                             'mean', 'sum', or 'none'.
        """
        super(TweedieLoss, self).__init__()
        if not (1 < p < 2):
            raise ValueError("Tweedie index parameter p must be in the range (1, 2).")
        self.p = p
        self.reduction = reduction

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        """
        Compute the Tweedie loss.

        Args:
            y_pred (torch.Tensor): Predicted values (can be any real number).
            y_true (torch.Tensor): Ground truth values (should be non-negative).

        Returns:
            torch.Tensor: Computed Tweedie loss.
        """
        y_pred = torch.clamp(y_pred, min=1e-6, max=100) 
        y_true = torch.maximum(y_true, torch.tensor(1e-6))

        if torch.isnan(y_pred).any() or torch.isinf(y_pred).any():
            raise ValueError("y_pred contains NaN or Inf!")

        if torch.isnan(y_true).any() or torch.isinf(y_true).any():
            raise ValueError("y_true contains NaN or Inf!")
        
        part1 = y_true * torch.pow(y_pred + 1e-6, 1 - self.p) / (1 - self.p)
        part2 = torch.pow(y_pred + 1e-6, 2 - self.p) / (2 - self.p)
        loss = -part1 + part2

        if torch.isnan(part1).any() or torch.isinf(part1).any():
            raise ValueError("part1 contains NaN or Inf!")

        if torch.isnan(part2).any() or torch.isinf(part2).any():
            raise ValueError("part2 contains NaN or Inf!")

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            raise ValueError("Loss contains NaN or Inf!")
        
        if self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        else:
            return loss

class M5_Evaluation():
    def __init__(self, root_path, modelname, save_path, con_category, con_state, SEQ_LEN, eval_mode, f_prefix, f_flag, group_flag):
        """
        :param root_path: data
        :param save_path: save
        """
        super(M5_Evaluation, self).__init__()
        self.root_path = root_path
        self.save_path = save_path + f_prefix
        self.con_category = con_category
        self.con_state = con_state
        self.group_flag = group_flag
        self.test_id_path = os.path.join(root_path+str(modelname)+"_m5_sub/"+f_flag, "test_seq_"+str(SEQ_LEN)+"_mode_"+str(eval_mode)+"_ID.csv")

        if eval_mode=="private":
            self.e_day = 1970
        else:
            self.e_day = 1942
    
    def score(self, predictions):
        DATA_PATH = self.root_path
        calendar = pd.read_csv(os.path.join(DATA_PATH, "calendar.csv"))
        selling_prices = pd.read_csv(os.path.join(DATA_PATH, "sell_prices.csv"))
        df_eval = pd.read_csv(os.path.join(DATA_PATH, "sales_train_evaluation.csv"))
        df_eval_private = pd.read_csv(os.path.join(DATA_PATH, "sales_test_evaluation.csv"))
        sample_submission = pd.read_csv(os.path.join(DATA_PATH, "sample_submission.csv"))

        df_eval_private = df_eval_private.iloc[:, 5:]
        df_eval = pd.concat([df_eval,df_eval_private], axis=1)

        key_names = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        all_ids = df_eval["id"].unique()

        sampled_ids = [id for id in all_ids if self.con_category in id and self.con_state in id]

        date_names = ["d_" + str(i) for i in range(1, self.e_day)]    # 1942
        dates = calendar["date"].unique()
        test_steps = 28

        df_sampled = (
            df_eval.set_index("id").loc[sampled_ids].reset_index()
        )

        df_train_sampled = df_sampled.loc[:, key_names + date_names[:-test_steps]]
        df_test_sampled = df_sampled.loc[:, date_names[-test_steps:]]
        df_test_id_sampled = df_sampled.loc[:, ["id"]+date_names[-test_steps:]]

        # Create DataFrame of predictions
        df_pred_sampled = pd.DataFrame(predictions, columns=df_test_sampled.columns)

        # Save results
        pred_id_df = pd.read_csv(self.test_id_path)
        df_pred_sampled['id'] = pred_id_df['id'].values
        df_test_id_sampled.to_csv(self.save_path + "labels.csv", index=False)
        df_pred_sampled.to_csv(self.save_path + "predictions.csv", index=False)
        if self.group_flag == 1:
            return 0
        else:
            wrmsse_evaluator = WRMSSEEvaluator(
                df_train_sampled, df_test_sampled, calendar, selling_prices, test_steps
            )
            df_pred_sampled = df_pred_sampled.drop(columns=['id'])
            print(f"Shape of df_pred_sampled: {df_pred_sampled.shape}")
            wrmsse = wrmsse_evaluator.score(df_pred_sampled)

            avg_wrmsse = np.mean(wrmsse)
            wrmsse.append(avg_wrmsse)
            column_names = [f"Level{i}" for i in range(1, 13)] + ["Avg"]
            df = pd.DataFrame([wrmsse], columns=column_names)
            df.to_csv(self.save_path + "wrmsse.csv", index=False)
            print(f"WRMSSE: {avg_wrmsse:.6f}")
            print(">>>>>>>>>>>>finished! Labels={}, Preds={}, Wrmsse={}".format(df_test_id_sampled.shape,df_pred_sampled.shape,df.shape))
            return 0

def validate_datasets(train_data, val_data):
    assert len(train_data) >= dist.get_world_size(), "Training dataset too small."
    assert len(val_data) >= dist.get_world_size(), "Validation dataset too small."

def gather_predictions(predictions, world_size):
    # merge
    predictions = torch.tensor(predictions).to('cuda')
    gathered_predictions = [torch.zeros_like(predictions) for _ in range(world_size)]
    dist.all_gather(gathered_predictions, predictions)
    return torch.cat(gathered_predictions, dim=0).cpu().numpy()

def test_m5(args, predictions):
    wrmsse = 0.0
    if args.data_name == "M5":
        if args.m5_con_category == "":
            flag = "store"
            f_prefix = args.m5_con_state + "_"
        elif any(char.isdigit() for char in args.m5_con_category):
            flag = "store_dept"
            f_prefix = args.m5_con_state + "_" + args.m5_con_category + "_"
        else:
            flag = "store_cat"
            f_prefix = args.m5_con_state + "_" + args.m5_con_category + "_"
        # result save
        save_path = args.root_path + str(args.model) + "_" + str(args.run_mode) + "_" + str(args.seq_len) + "_" + str(args.m5_eval_mode) + "/" + str(flag) + "/"
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)
        #predictions = gather_predictions(predictions, dist.get_world_size())
        m5_evaluation = M5_Evaluation(args.root_path, args.model, save_path, con_category = args.m5_con_category, 
                                con_state = args.m5_con_state, SEQ_LEN=args.seq_len, eval_mode=args.m5_eval_mode, f_prefix=f_prefix, f_flag=flag, group_flag=args.group_flag)
        wrmsse = m5_evaluation.score(predictions)
    return wrmsse

def main(args, config):
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    dist.init_process_group(backend='nccl')
    assert args.batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()

    world_size = dist.get_world_size()

    assert args.batch_size % world_size == 0, "bach size should matchs GPU"
    args.batch_size = args.batch_size // world_size

    device = rank % torch.cuda.device_count()
    print("rank: ", rank)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, world_size={dist.get_world_size()}.")
    mses = []
    maes = []
    args.itr = 1

    print(args)
    for ii in range(args.itr):

        #setting = '{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_gl{}_df{}_eb{}_itr{}'.format(args.model_id, 336, args.label_len, args.pred_len,
        #                                                                args.d_model, args.n_heads, args.e_layers, args.gpt_layers, 
        #                                                                args.d_ff, args.embed, ii)
        setting = args.model_id
        
        path = os.path.join(args.checkpoints, setting)
        
        if not os.path.exists(path):
            if rank == 0:
                os.makedirs(path, exist_ok=True)

        if args.target_data=="M5":
            m5_split = M5_Split(args.m5_root_path, model_name=args.model, seq_len=args.seq_len, eval_mode=args.m5_eval_mode, 
                                con_category=args.m5_con_category, con_state=args.m5_con_state)
            if args.group_flag == 1:
                status = m5_split.process_group()
            else:
                status = m5_split.process()
            print("M5 splited successfully!")

        # Load the data
        train_data, train_loader, test_data, test_loader, vali_data, vali_loader, train_sampler, val_sampler = prepare_data_loaders(args, config)
        validate_datasets(train_data, vali_data)
        print("Data loaded successfully!")
        time_now = time.time()
        train_steps = len(train_loader)

        if args.model == 'PatchTST':
            model = PatchTST(args, device)
            model.to(device)
        elif args.model == 'CMPatchTST':
            model = CMPatchTST(args, device)
            model.to(device)
        elif args.model == 'DLinear':
            model = DLinear(args, device)
            model.to(device)
        elif args.model == 'TEMPO':
            model = TEMPO(args, device)
            model.to(device)
        elif args.model == 'T5':
            model = T54TS(args, device)
            model.to(device)
        elif 'ETSformer' in args.model:
            model = ETSformer(args, device)
            model.to(device)
        elif 'iTransformer' in args.model:
            model = iTransformer(args, device)
            model.to(device)
        elif 'TimeXer' in args.model:
            model = TimeXer(args, device)
            model.to(device)
        elif 'TGTSF' in args.model:
            model = TGTSF(args, device)
            model.to(device)
        elif 'TimeMixer' in args.model:
            model = TimeMixer(args, device)
            model.to(device)
        elif args.model == 'CONECT':
            model = CONECT(args, device)
            model.to(device)
        elif args.model == 'CONECT_multi':
            model = CONECT_multi(args, device)
            model.to(device)
        else:
            model = GPT4TS(args, device)
        # mse, mae = test(model, test_data, test_loader, args, device, ii)
        # model.to(device)

        if args.run_mode == "FinTune" or args.run_mode == "ZeroShot":
            if args.load_checkpoint_path and os.path.exists(args.load_checkpoint_path):
                if rank == 0:
                    print(f">>>>>>> Loading checkpoint from {args.load_checkpoint_path}")
                    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
                    checkpoint = torch.load(
                        args.load_checkpoint_path,
                        map_location=device
                    )
                    missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
                    if missing_keys:
                        print(f"Missing keys in state_dict: {missing_keys}")
                    if unexpected_keys:
                        print(f"Unexpected keys in state_dict: {unexpected_keys}")
                dist.barrier() 
            else:
                if rank == 0:
                    print(">>>>>>> args.load_checkpoint_path=",args.load_checkpoint_path)
                    raise Exception("No checkpoint provided or invalid path, using random initialization.")
                dist.barrier()
            
            # 
            if args.run_mode == "ZeroShot":
                print("Running in ZeroShot mode. Skipping training and directly testing the model.")
                model = DDP(model.to(device), device_ids=[device], find_unused_parameters=True)  # 包装为DDP
                mse, mae, predictions = test(model, test_data, test_loader, args, device, ii)
                torch.cuda.empty_cache()
                print('ZeroShot test results - mse: {:.4f}, mae: {:.4f}'.format(mse, mae))
                wrmsse = test_m5(args, predictions)
                return

        model = DDP(model.to(device), device_ids=[device],find_unused_parameters=True)
        params = model.parameters()

        # Assuming you have 4 GPUs
        num_gpus = torch.cuda.device_count()
        effective_learning_rate = args.learning_rate * dist.get_world_size()

        reg_flag=False
        if reg_flag and (args.model=="CONECT" or args.model=="CONECT_multi"):
            print(">>>adding weight_decay...")
            model_optim = torch.optim.Adam([
                {'params': model.module.out_layer.parameters(), 'weight_decay': 1e-4},
                {'params': model.module.patch_embedding.parameters(), 'weight_decay': 1e-4},
                {'params': model.module.our_model.parameters(), 'weight_decay': 1e-4},
                {'params': model.module.gpt2.parameters(), 'weight_decay': 1e-4}
            ], lr=effective_learning_rate)
        else:
            model_optim = torch.optim.Adam(params, lr=effective_learning_rate)

        # model_optim = torch.optim.Adam(params, lr=effective_learning_rate)
        # model_optim = torch.optim.Adam(params, lr=args.learning_rate)

        # Implement gradual warmup
        warmup_factor = 1.0 / 1000
        warmup_iters = 1000

        def adjust_learning_rate_batch(optimizer, epoch, iteration, num_iter):
            if epoch < 5:
                alpha = iteration / (num_iter * 5)
                lr_mult = warmup_factor * (1 - alpha) + alpha
            else:
                lr_mult = 1.0
            
            for param_group in optimizer.param_groups:
                param_group['lr'] = effective_learning_rate * lr_mult

        early_stopping = EarlyStopping_dist(patience=args.patience, verbose=True, args=args)
        if args.loss_func == 'mse':
            criterion = nn.MSELoss()
        elif args.loss_func == 'smape':
            class SMAPE(nn.Module):
                def __init__(self):
                    super(SMAPE, self).__init__()
                def forward(self, pred, true):
                    return torch.mean(200 * torch.abs(pred - true) / (torch.abs(pred) + torch.abs(true) + 1e-8))
            criterion = SMAPE()
        elif args.loss_func == 'tweedie':
            criterion = TweedieLoss(p=1.1)
            print(">>>>> Using TweedieLoss")
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=args.tmax, eta_min=1e-8)

        for epoch in range(args.train_epochs):
            train_sampler.set_epoch(epoch)
            val_sampler.set_epoch(epoch)

            iter_count = 0
            train_loss = []
            epoch_time = time.time()
            #all_outputs_list = []
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid) in tqdm(enumerate(train_loader),total = len(train_loader)):
                if False:
                    adjust_learning_rate_batch(model_optim, epoch, i, len(train_loader))
                
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(device)

                batch_y = batch_y.float().to(device)
                batch_x_mark = batch_x_mark.float().to(device)
                batch_y_mark = batch_y_mark.float().to(device)

                mask = mask.float().to(device)
                text_x = text_x.float().to(device)
                seq_trend = seq_trend.float().to(device)
                seq_seasonal = seq_seasonal.float().to(device)
                seq_resid = seq_resid.float().to(device)

                # print(seq_seasonal.shape)
                if args.model == 'TEMPO' or args.model == 'TEMPO_multi':
                    outputs = model(batch_x, ii, seq_trend, seq_seasonal, seq_resid) #+ model(seq_seasonal, ii) + model(seq_resid, ii)
                elif 'former' in args.model:
                    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)
                    outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                elif args.model == 'CONECT':
                    outputs, outputs_s, entro_loss,_ = model(batch_x, ii, mask, text_x, batch_x_mark)
                elif args.model == 'CONECT_multi':
                    outputs, outputs_s, entro_loss,_ = model(batch_x, ii, mask, text_x, batch_x_mark)
                elif args.model == 'TimeXer' or args.model == 'CMPatchTST' or args.model == 'TGTSF':
                    outputs = model(batch_x, batch_x_mark, mask, text_x)
                else:
                    outputs = model(batch_x, ii)

                outputs = outputs[:, -args.pred_len:, :]
                batch_y = batch_y[:, -args.pred_len:, :].to(device)
                outputs.retain_grad()
                loss = criterion(outputs, batch_y) 

                if args.model == 'CONECT':
                    outputs_s = outputs_s[:, -args.pred_len:, :]
                    outputs_s.retain_grad()
                    loss_s = criterion(outputs_s, batch_y)
                    loss_cf = F.softplus(loss_s - loss + args.delta)
                    loss = loss + args.cf_weight * loss_cf + args.en_weight * entro_loss
                if args.model == 'GPT4TS_multi' or args.model == 'TEMPO_t5':
                    if not args.no_stl_loss:
                        loss += args.stl_weight*loss_local
                train_loss.append(loss.item())

                if (i + 1) % 1000 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

            train_loss = np.average(train_loss)
            vali_loss = vali(model, vali_data, vali_loader, criterion, args, device, ii)
            test_loss = vali(model, test_data, test_loader, criterion, args, device, ii)
            #mse, mae, predictions = test(model, test_data, test_loader, args, device, ii)
            
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))

            if args.cos:
                scheduler.step()
                print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
            else:
                adjust_learning_rate(model_optim, epoch + 1, args)
            
            if dist.get_rank() == 0:
                early_stopping(vali_loss, model, path, rank=0)
                stop_training = early_stopping.early_stop
            else:
                stop_training = False

            stop_training_tensor = torch.tensor(stop_training, dtype=torch.bool, device=device)
            dist.broadcast(stop_training_tensor, src=0)
            stop_training = bool(stop_training_tensor.item())

            dist.barrier()

            if stop_training:
                print(f"[Rank {dist.get_rank()}] Early stopping triggered. Exiting...")
                break

        dist.barrier()  # Ensure all processes reach this point
        
        best_model_path = path + '/' + 'checkpoint.pth'
        if dist.get_rank() == 0:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                raise ValueError(f"Invalid model file: {path}")
        dist.barrier()  # Ensure all ranks wait for the model loading
        
        model.module.load_state_dict(torch.load(best_model_path, map_location=f'cuda:{dist.get_rank()}'), strict=False)
        
        mse, mae, predictions = test(model, test_data, test_loader, args, device, ii)
        torch.cuda.empty_cache()
        print('test on the ' + str(args.target_data) + ' dataset: mse:' + str(mse) + ' mae:' + str(mae))
        
        if args.target_data=="M5":
            wrmsse = test_m5(args, predictions)
    
        mses.append(mse)
        maes.append(mae)

    print("mse_mean = {:.4f}, mse_std = {:.4f}".format(np.mean(mses), np.std(mses)))
    print("mae_mean = {:.4f}, mae_std = {:.4f}".format(np.mean(maes), np.std(maes)))

    # Clean up
    if dist.is_initialized():
        dist.destroy_process_group()
    else:
        print("Finished!")
    
def remove_target(train_data: str, target_data: str) -> str:
    """
    Remove target_data from train_data and handle comma separators.

    :param train_data: A string containing multiple dataset names, separated by commas
    :param target_data: The dataset name to remove
    :return: The updated train_data string after removing target_data
    """
    # Split train_data into a list by commas
    train_data_list = train_data.split(",")

    # Remove target_data
    train_data_list = [data for data in train_data_list if data != target_data]

    # Join the list back into a comma-separated string
    updated_train_data = ",".join(train_data_list)

    return updated_train_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CONECT')

    parser.add_argument('--model_id', type=str, default='weather_model_debug')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--task_name', type=str, default='long_term_forecast')

    parser.add_argument('--run_mode', type=str, default='PreTrain') # 'FinTune' 'ZeroShot'
    parser.add_argument('--context_mode', type=int, default=0)    # 1
    parser.add_argument('--cov_mode', type=str, default='OT')   # 'FULL'

    parser.add_argument('--prompt', type=int, default=0)
    parser.add_argument('--num_nodes', type=int, default=1)

    parser.add_argument('--seq_len', type=int, default=512)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)

    parser.add_argument('--decay_fac', type=float, default=0.9)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--lradj', type=str, default='type3')
    parser.add_argument('--patience', type=int, default=3)

    parser.add_argument('--gpt_layers', type=int, default=6)
    parser.add_argument('--is_gpt', type=int, default=1)
    parser.add_argument('--e_layers', type=int, default=3)
    parser.add_argument('--d_model', type=int, default=768)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--d_ff', type=int, default=768)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--patch_size', type=int, default=16)
    parser.add_argument('--kernel_size', type=int, default=25)
    parser.add_argument('--n_vars', type=int, default=105)
    parser.add_argument('--glb_num', type=int, default=0)
    parser.add_argument('--k_num', type=int, default=10)
    
    parser.add_argument('--loss_func', type=str, default='mse')
    parser.add_argument('--pretrain', type=int, default=1)
    parser.add_argument('--freeze', type=int, default=1)
    parser.add_argument('--model', type=str, default='TEMPO_multi')
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--max_len', type=int, default=-1)
    parser.add_argument('--hid_dim', type=int, default=16)
    parser.add_argument('--tmax', type=int, default=10)
    parser.add_argument('--delta', type=float, default=1.0)
    parser.add_argument('--cf_weight', type=float, default=1.0)
    parser.add_argument('--en_weight', type=float, default=0.1)

    parser.add_argument('--itr', type=int, default=3)
    parser.add_argument('--cos', type=int, default=0)
    parser.add_argument('--equal', type=int, default=1, help='1: equal sampling, 0: dont do the equal sampling')
    parser.add_argument('--pool', action='store_true', help='whether use prompt pool')
    parser.add_argument('--no_stl_loss', action='store_true', help='whether use prompt pool')

    parser.add_argument('--stl_weight', type=float, default=0.01)
    parser.add_argument('--config_path', type=str, default='./data_config.yml')
    parser.add_argument('--datasets', type=str, default='exchange')
    parser.add_argument('--target_data', type=str, default='ETTm1')
    #eval_data
    parser.add_argument('--eval_data', type=str, default='exchange')

    parser.add_argument('--use_token', type=int, default=0)
    parser.add_argument('--electri_multiplier', type=int, default=1)
    parser.add_argument('--traffic_multiplier', type=int, default=1)
    parser.add_argument('--embed', type=str, default='timeF')

    parser.add_argument('--m5_eval_mode', type=str, default="private", help="Anything extra")
    parser.add_argument('--m5_con_category', type=str, default="", help="Anything extra")
    parser.add_argument('--m5_con_state', type=str, default="", help="Anything extra")
    parser.add_argument('--m5_root_path', type=str, default="./datasets/m5/", help="M5 root path, the same with yaml")
    parser.add_argument('--group_flag', type=int, default=0)

    parser.add_argument('--load_checkpoint_path', type=str, default="", help='Path to a pretrained checkpoint')

    parser.add_argument('--few_shot_ratio', type=float, default=1.0)

    #args = parser.parse_args([])
    args = parser.parse_args()
    if args.run_mode == "ZeroPretrain":
        args.datasets = remove_target(args.datasets, args.target_data)
        args.eval_data = remove_target(args.eval_data, args.target_data)
    config = get_init_config(args.config_path)
    main(args, config)