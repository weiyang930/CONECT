import os
import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from tempo.utils.timefeatures import time_features
from tempo.utils.tools import convert_tsf_to_dataframe
import warnings
from pathlib import Path
import pickle
from statsmodels.tsa.seasonal import STL
import re
from tqdm import tqdm
from transformers import BertTokenizer, BertModel
from tempo.data_provider.data_context import DataContext
from tempo.data_provider.m5 import M5_Split

warnings.filterwarnings('ignore')

stl_position = 'stl/'

class Dataset_Monash(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', 
                 percent=100, data_name = 'etth2', max_len=-1, train_all=False):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        files = os.listdir(self.root_path)
        # import pdb; pdb.set_trace()
        # try:
        #     # with open(os.path.join(self.root_path, 'all_datasets_windows.pkl'), 'rb') as f:
        #     #     all_datasets = pickle.load(f)
        # except:
        all_datasets = {}
        files_with_path = [os.path.join(self.root_path, f) for f in files]
        for file_path in files_with_path:  
            if 'windows' not in file_path:
                continue
            if 'all_datasets' not in file_path:
                key = file_path.split('/')[-1].split('_window')[0]
                with open(file_path, 'rb') as f: 
                    dataset = pickle.load(f)
                # print(key)
                # import pdb; pdb.set_trace()
                all_datasets[key] = dataset
        
        self.all_datasets_list = []
        for key in all_datasets:
            # import pdb; pdb.set_trace()
            lists_Data = list(all_datasets[key].values())
            inner_data = sum(lists_Data, [])
            self.all_datasets_list.extend(list(inner_data))
        # self.all_datasets_list = sum([list(all_datasets[key].values()) for key in all_datasets], [])

        # print(len(self.all_datasets_list))
        # import pdb; pdb.set_trace()

        # if self.timeenc == 0:
        #     df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
        #     df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
        #     df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
        #     df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
        #     data_stamp = df_stamp.drop(['date'], 1).values
        # elif self.timeenc == 1:
        #     data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
        #     data_stamp = data_stamp.transpose(1, 0)

        # self.data_x = data[border1:border2]
        # self.data_y = data[border1:border2]
        # self.data_stamp = data_stamp

        # self.trend_stamp = trend_stamp[border1:border2]
        # self.seasonal_stamp = seasonal_stamp[border1:border2]
        # self.resid_stamp = resid_stamp[border1:border2]

    def __getitem__(self, index):
        
        seq_x = self.all_datasets_list[index]['x']['target']
        seq_y = self.all_datasets_list[index]['y']['target']
        seq_x_mark = np.zeros_like(seq_x).reshape(-1, 1)
        seq_y_mark = np.zeros_like(seq_y).reshape(-1, 1)
        seq_trend = self.all_datasets_list[index]['x_trend']
        seq_seasonal = self.all_datasets_list[index]['x_seasonal']
        seq_resid = self.all_datasets_list[index]['x_resid']

        return np.expand_dims(seq_x, axis=-1), \
        np.expand_dims(seq_y, axis=-1), \
        np.repeat(seq_x_mark, 4, axis=1),\
        np.repeat(seq_y_mark, 4, axis=1), \
        torch.tensor(np.expand_dims(seq_trend, axis=-1)), \
        torch.tensor(np.expand_dims(seq_seasonal, axis=-1)), \
        torch.tensor(np.expand_dims(seq_resid, axis=-1))
    
    def __len__(self):
        return len(self.all_datasets_list)-1
    
    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_M5(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='m5_data.csv',
                 target='OT', scale=True, log_transform=False, timeenc=0, freq='D',
                 percent=100, data_name = 'M5', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[1,1,0,0,0],
                 m5_eval_mode="private", m5_con_category="",m5_con_state="", model_name="PatchTST",target_num=1):
        # size [seq_len, label_len, pred_len]
        self.flag = flag
        # info
        if size == None:
            self.seq_len = 366 #180
            self.label_len = 14
            self.pred_len = 28
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        self.features = features
        self.target = target
        self.scale = scale
        self.log_transform = log_transform
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        self.m5_split = M5_Split(root_path, model_name=model_name, seq_len=self.seq_len, eval_mode=m5_eval_mode, 
                            con_category=m5_con_category, con_state=m5_con_state)
        
        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name

        self.__read_data__()
        self.__get_sample__()

        #if len(self.curr_data)%self.num_items != 0:
        #    raise Exception("Wrong: len(data)=",len(self.curr_data)," | self.num_items=",self.num_items)
    
    def __get_sample__(self):
        self.samples = []
        for i in range(self.num_items):
            item_start = i * self.group_size
            item_end = (i + 1) * self.group_size
            # Sliding window within each group
            for j in range(item_start, item_end - self.seq_len - self.pred_len + 1, self.pred_len):
                seq_x_start = j
                seq_x_end = j + self.seq_len
                seq_y_start = seq_x_end - self.label_len
                seq_y_end = seq_y_start + self.label_len + self.pred_len
                self.samples.append((seq_x_start, seq_x_end, seq_y_start, seq_y_end))
        return 0

    def __read_data__(self):
        self.scaler = StandardScaler()

        N, train_path, valid_path, test_path = self.m5_split.get_data_path()
        self.num_items = N

        train_data_path = train_path
        if self.flag == "val":
            curr_data_path = valid_path
        elif self.flag == "test":
            curr_data_path = test_path

        train_raw_data = pd.read_csv(train_data_path)  # 17420
        if self.flag != "train":
            curr_raw_data = pd.read_csv(curr_data_path)  # 17420

        if self.features == 'M' or self.features == 'MS':
            train_data = train_raw_data[train_raw_data.columns[1:]]
            if self.flag != "train":
                curr_data = curr_raw_data[curr_raw_data.columns[1:]]
        elif self.features == 'S':
            train_data = train_raw_data[[self.target]]
            if self.flag != "train":
                curr_data = curr_raw_data[[self.target]]
        else:
            raise ValueError(f"Unsupported features mode: {self.features}")

        # transfer to numpy
        train_data_np = train_data.values
        if self.flag != "train":
            curr_data_np = curr_data.values

        if self.log_transform:
            if np.any(train_data_np < 0):
                raise Exception("Training data contains negative values, log(1+x) might be invalid.")
            # train
            train_data_np = np.log1p(train_data_np)  # log(1 + x)
            # val/test
            if self.flag != "train":
                curr_data_np = np.log1p(curr_data_np)


        if self.scale:
            self.scaler.fit(train_data.values)
            if self.flag != "train":
                curr_data = self.scaler.transform(curr_data_np)
            else:
                curr_data = self.scaler.transform(train_data_np)
        else:
            if self.flag != "train":
                curr_data = curr_data_np
            else:
                curr_data = train_data_np

        self.group_size = len(curr_data) // self.num_items

        if self.flag != "train":
            df_stamp = curr_raw_data[['date']]
        else:
            df_stamp = train_raw_data[['date']]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)

        if "TEMPO" in self.model_name:
            data_raw = pd.DataFrame.join(df_stamp, pd.DataFrame(curr_data))
            trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, data_name=self.data_name, K=self.num_items, L=self.group_size)
        else:
            trend_stamp, seasonal_stamp, resid_stamp = np.ones_like(curr_data), np.ones_like(curr_data), np.ones_like(curr_data)

        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.date.apply(lambda row: row.year, 1)
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            if True:
                data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
                data_stamp = data_stamp.transpose(1, 0)
            else:
                data_stamp = generate_time_features(df_stamp[['date']], freq="H")
        if self.context_mode:
            if self.flag != "train":
                df_stamp = curr_raw_data[['date']]
            else:
                df_stamp = train_raw_data[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            curr_data, mask = self.context_extractor.context_loader(curr_data, df_stamp)
            self.mask = mask    
        else:
            self.mask = np.ones_like(curr_data)

        self.data_x = curr_data
        self.data_y = curr_data
        self.data_stamp = data_stamp

        self.data_text = curr_data
        self.trend_stamp = trend_stamp
        self.seasonal_stamp = seasonal_stamp
        self.resid_stamp = resid_stamp
        return 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s_begin, s_end, r_begin, r_end = self.samples[index]

        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            seq_x = self.data_x[s_begin:s_end, -1:]
            seq_y = self.data_y[r_begin:r_end, -1:]
            text_x = self.data_text[s_begin:s_end]
            seq_x_mark = self.data_stamp[s_begin:s_end]
            seq_y_mark = self.data_stamp[r_begin:r_end]
            seq_trend = self.trend_stamp[s_begin:s_end, -1:]
            seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
            seq_resid = self.resid_stamp[s_begin:s_end, -1:]
            mask = self.mask[s_begin:s_end, -1:]
        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def inverse_transform(self, data):
        """
        Call this for test data or whenever you need to recover the original sales scale.
        data: numpy array or torch.Tensor (make sure it has the same shape as self.data_x, or a compatible shape)
        Order: first StandardScaler.inverse_transform -> then expm1
        """
        # If input is a torch.Tensor, convert it to numpy first
        is_tensor = False
        if isinstance(data, torch.Tensor):
            is_tensor = True
            device = data.device
            data = data.detach().cpu().numpy()

        # (1) If StandardScaler was applied, inverse_transform first
        if self.scale:
            data = self.scaler.inverse_transform(data)

        # (2) If log(1+x) transform was applied, use expm1 to recover the original sales values
        if self.log_transform:
            data = np.expm1(data)  # Equivalent to exp(data) - 1

        # If the original input was a tensor, convert back to torch.Tensor
        if is_tensor:
            data = torch.tensor(data, dtype=torch.float32, device=device)

        return data


    def stl_resolve(self, data_raw, data_name, K, L):
        """
        STL Global Decomposition for multiple variables (without 'variable' column)
        
        Args:
            data_raw: DataFrame with shape [K*L, 1+M] (no 'variable' column).
            data_name: Name of the dataset.
            K: Number of variables.
            L: Number of time steps for each variable.
        """
        self.data_name = data_name
        save_stl = stl_position + self.data_name
        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'

        if False and os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
            print(f"Load stl from {self.save_stl}...")
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)
            
            # Initialize tensors to store results
            n, m = data_raw.shape
            trend_stamp = torch.zeros([n, m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([n, m], dtype=torch.float32)
            resid_stamp = torch.zeros([n, m], dtype=torch.float32)

            for k in tqdm(range(K), desc="Processing variables"):
                start_idx = k * L
                end_idx = (k + 1) * L
                group = data_raw.iloc[start_idx:end_idx]  # Extract the time series for variable k

                cols = group.columns  # Get feature columns
                for i, col in enumerate(cols):
                    df = group[col]
                    if 'weather' in self.data_name:
                        res = STL(df, period=24 * 6).fit()
                    elif 'ill' in self.data_name:
                        res = STL(df, period=7).fit()
                    elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'PTF' in self.data_name:
                        res = STL(df, period=24).fit()
                    else:
                        res = STL(df, period=24 * 2).fit()

                    # Store the results in the correct indices
                    trend_stamp[start_idx:end_idx, i] = torch.tensor(res.trend.values, dtype=torch.float32)
                    seasonal_stamp[start_idx:end_idx, i] = torch.tensor(res.seasonal.values, dtype=torch.float32)
                    resid_stamp[start_idx:end_idx, i] = torch.tensor(res.resid.values, dtype=torch.float32)

            # Save results
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
            print(f"Save stl to {self.save_stl}...")

        return trend_stamp, seasonal_stamp, resid_stamp


class Dataset_AULF(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='PTF_new.csv',
                 target='OT', scale=True, timeenc=0, freq='m', 
                 percent=100, data_name = 'PTF', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[0,0,0,0,1],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST",target_num=1):
        #
        HIST_DICT = {"AULF": 48, }
        PRED_DICT = {"AULF": 48, }
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.flag = flag

        self.hist_len = HIST_DICT[data_name]
        #self.pred_len = PRED_DICT[data_name]
        if self.pred_len > PRED_DICT[data_name]:
            raise Exception("AULF pred_len max = {}, new curr len={}".format(PRED_DICT[data_name], self.pred_len))
        self.group_size = 96    #self.hist_len + self.pred_len
        
        
        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name
        
        self.__read_data__()
        self.__get_sample__()

        self.enc_in = self.data_x.shape[-1]

    def __get_sample__(self):
        self.samples = []
        for i in range(self.num_items_curr):
            item_start = i * self.data_group_size
            item_end = (i + 1) * self.data_group_size

            # Sliding window within each group
            for j in range(item_start, item_end - self.seq_len - self.pred_len + 1, self.pred_len):
                seq_x_start = j
                seq_x_end = j + self.seq_len
                seq_y_start = seq_x_end - self.label_len
                seq_y_end = seq_y_start + self.label_len + self.pred_len
                self.samples.append((seq_x_start, seq_x_end, seq_y_start, seq_y_end, i))
        
        return 0

    def stl_resolve(self, data_raw, data_name, K, L):
        """
        STL Global Decomposition for multiple variables (without 'variable' column)
        
        Args:
            data_raw: DataFrame with shape [K*L, 1+M] (no 'variable' column).
            data_name: Name of the dataset.
            K: Number of variables.
            L: Number of time steps for each variable.
        """
        self.data_name = data_name
        save_stl = stl_position + self.data_name
        if self.flag != "train":
            save_stl = save_stl + "/test_" + str(self.seq_len) + "_" + str(self.pred_len)
        else:
            save_stl = save_stl + "/train_" + str(self.seq_len) + "_" + str(self.pred_len)
        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'

        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)
            
            # Initialize tensors to store results
            n, m = data_raw.shape
            trend_stamp = torch.zeros([n, m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([n, m], dtype=torch.float32)
            resid_stamp = torch.zeros([n, m], dtype=torch.float32)

            for k in tqdm(range(K), desc="Processing variables"):
                start_idx = k * L
                end_idx = (k + 1) * L
                group = data_raw.iloc[start_idx:end_idx]  # Extract the time series for variable k

                cols = group.columns  # Get feature columns
                for i, col in enumerate(cols):
                    df = group[col]
                    if 'weather' in self.data_name:
                        res = STL(df, period=24 * 6).fit()
                    elif 'ill' in self.data_name:
                        res = STL(df, period=7).fit()
                    elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'PTF' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'FNF' in self.data_name:
                        res = STL(df, period=24 * 2).fit()
                    else:
                        res = STL(df, period=24 * 2).fit()

                    # Store the results in the correct indices
                    trend_stamp[start_idx:end_idx, i] = torch.tensor(res.trend.values, dtype=torch.float32)
                    seasonal_stamp[start_idx:end_idx, i] = torch.tensor(res.seasonal.values, dtype=torch.float32)
                    resid_stamp[start_idx:end_idx, i] = torch.tensor(res.resid.values, dtype=torch.float32)

            # Save results
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
            print(f"Save stl to {self.save_stl}...")

        return trend_stamp, seasonal_stamp, resid_stamp

    def __encoder__(self, df, batch_size=8, max_length=512, model_name="bert-base-uncased"):
        """
        Encode a DataFrame with a single column "Text" to a numpy ndarray of shape [L, 768].

        Parameters:
        - df: DataFrame with a single column "Text"
        - batch_size: Number of texts to process in one batch
        - max_length: Maximum token length for BERT model input
        - model_name: Name of the pretrained BERT model

        Returns:
        - ndarray of shape [L, 768] with encoded embeddings
        """
        #
        save_path = 'context/' + self.data_name + '/c_text.npy'
        if os.path.isfile(save_path):
            print(f"Loading embeddings from {save_path}...")
            return np.load(save_path)

        # Load tokenizer and model
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name).to('cuda')


        if isinstance(df, np.ndarray):
            df = pd.DataFrame(df, columns=["Text"])
        
        # Preprocess the text
        texts = df["Text"].tolist()
        texts = [re.sub(r"[^a-zA-Z0-9 ]+", "", text) for text in texts]

        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to('cuda')

            with torch.no_grad():
                outputs = model(**inputs)

            # Extract [CLS] token embeddings (sentence-level representation)
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(batch_embeddings)

        # Concatenate all embeddings and convert to numpy array
        if all_embeddings:
            all_embeddings = torch.cat(all_embeddings, dim=0).cpu().numpy()

        print(f"Saving embeddings to {save_path}...")
        np.save(save_path, all_embeddings)

        return all_embeddings

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          "AULF_train.csv"))

        df_raw_test = pd.read_csv(os.path.join(self.root_path,
                                          "AULF_test.csv"))

        #df_raw = df_raw[:360000]
        self.num_items = len(df_raw_test) // self.group_size
        
        raw_values = df_raw_test.values  # shape=(N, D)
        raw_values = raw_values.reshape(self.num_items, self.group_size, -1)    # (num_items, group_size, D)
        
        # 
        train_raw_data = df_raw.values    # (num_items * hist_len, D)

        if self.flag!="train":
            # Take [hist_len - seq_len : hist_len + pred_len] for each group
            # shape = (num_items, seq_len + pred_len, D)
            start_idx = self.hist_len - self.seq_len  # Note the boundary
            end_idx   = self.hist_len + self.pred_len
            if start_idx < 0:
                raise ValueError(
                    f"Slice range out of bounds: hist_len({self.hist_len}) < seq_len({self.seq_len})"
                    f"causes start_idx={start_idx} < 0"
                )
            data_part = raw_values[:, start_idx : end_idx, :]
            curr_raw_data = data_part.reshape(-1, data_part.shape[-1])

        if self.features == 'M' or self.features == 'MS' or self.features == 'S':
            train_data = train_raw_data[:, 1:2]
            curr_text = train_raw_data[:, -1:]
            curr_text = curr_text[::self.group_size, :]
            if self.flag != "train":
                curr_data = curr_raw_data[:, 1:2]
                curr_text = curr_raw_data[:, -1:]
                curr_text = curr_text[::self.pred_len+self.seq_len, :]
        
        curr_text = self.__encoder__(curr_text)
        if self.scale:
            self.scaler.fit(train_data)
            if self.flag != "train":
                curr_data = self.scaler.transform(curr_data)
                K = len(curr_data)//(self.pred_len+self.seq_len)
                self.data_group_size = (self.pred_len+self.seq_len)
                self.num_items_curr = K
            else:
                curr_data = self.scaler.transform(train_data)
                K = len(curr_data)//self.group_size
                self.data_group_size = self.group_size
                self.num_items_curr = K
            
        else:
            if self.flag != "train":
                curr_data = curr_data
            else:
                curr_data = train_data

        if self.flag != "train":
            df_stamp = curr_raw_data[:,0:1]
        else:
            df_stamp = train_raw_data[:,0:1]

        df_stamp = pd.DataFrame(df_stamp, columns=["date"]) 
        df_stamp['date'] = pd.to_datetime(df_stamp['date']) 
        
        data_raw = pd.DataFrame.join(df_stamp, pd.DataFrame(curr_data))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, data_name=self.data_name, K=K, L=self.group_size)

        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            curr_data, mask = self.context_extractor.context_loader(curr_data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(curr_data)

        self.data_x = curr_data
        self.data_y = curr_data
        self.data_stamp = data_stamp

        self.data_text = curr_text
        self.trend_stamp = trend_stamp
        self.seasonal_stamp = seasonal_stamp
        self.resid_stamp = resid_stamp

    def __getitem__(self, index):
        s_begin, s_end, r_begin, r_end, i = self.samples[index]
        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = np.repeat(self.data_text[i:i+1, :], repeats=s_end-s_begin, axis=0)
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            seq_x = self.data_x[s_begin:s_end, -1:]
            seq_y = self.data_y[r_begin:r_end, -1:]
            text_x = np.repeat(self.data_text[i:i+1, :], repeats=s_end-s_begin, axis=0)
            seq_x_mark = self.data_stamp[s_begin:s_end]
            seq_y_mark = self.data_stamp[r_begin:r_end]
            seq_trend = self.trend_stamp[s_begin:s_end, -1:]
            seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
            seq_resid = self.resid_stamp[s_begin:s_end, -1:]
            mask = self.mask[s_begin:s_end, -1:]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        #all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        all_lens = len(self.samples)
        return all_lens

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Toy(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 percent=10, data_name = 'weather', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[1,1,1,0,0],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST",target_num=1):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name

        self.__read_data__()
        
        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        # self.save_stl = 'stl/' 
     

    def stl_resolve(self, data_raw):
        """
        STL Global Decomposition
        """
        
        save_stl = stl_position +  self.data_name   
        # save_stl = 'stl/' + 'weather'   

        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'
        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)

            [n,m] = data_raw.shape

            trend_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            resid_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)

            cols = data_raw.columns
            for i, col in enumerate(cols):
                df = data_raw[col]
                # df = df.resample(self.args.freq).mean().ffill()
                
                
                if 'weather' in self.data_name: # == 'weather':
                    res = STL(df, period = 24*6).fit()
                elif 'ill' in self.data_name:
                    res = STL(df).fit() # , period = 7 52？
                elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                    res = STL(df, period = 24).fit()
                elif 'ettm1' in self.data_name or 'ettm2' in self.data_name:
                    res = STL(df, period = 24*4).fit()
                elif 'traffic' in self.data_name  or 'electricity' in self.data_name:
                    res = STL(df, period = 24).fit()
                else:
                    res = STL(df).fit()
                
                trend_stamp[:, i] = torch.tensor(np.array(res.trend.values), dtype=torch.float32)
                seasonal_stamp[:, i] = torch.tensor(np.array(res.seasonal.values), dtype=torch.float32)
                resid_stamp[:, i] = torch.tensor(np.array(res.resid.values), dtype=torch.float32)
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
        return trend_stamp, seasonal_stamp, resid_stamp

    def __encoder__(self, df, batch_size=8, max_length=512, model_name="bert-base-uncased"):
        """
        Encode a DataFrame with a single column "Text" to a numpy ndarray of shape [L, 768].

        Parameters:
        - df: DataFrame with a single column "Text"
        - batch_size: Number of texts to process in one batch
        - max_length: Maximum token length for BERT model input
        - model_name: Name of the pretrained BERT model

        Returns:
        - ndarray of shape [L, 768] with encoded embeddings
        """
        #
        save_path = 'context/' + self.data_name + '/c_text.npy'
        if os.path.isfile(save_path):
            print(f"Loading embeddings from {save_path}...")
            return np.load(save_path)

        # Load tokenizer and model
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name).to('cuda')


        if isinstance(df, np.ndarray):
            df = pd.DataFrame(df, columns=["Text"])
        
        # Preprocess the text
        texts = df["Text"].tolist()
        texts = [re.sub(r"[^a-zA-Z0-9 ]+", "", text) for text in texts]

        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to('cuda')

            with torch.no_grad():
                outputs = model(**inputs)

            # Extract [CLS] token embeddings (sentence-level representation)
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(batch_embeddings)

        # Concatenate all embeddings and convert to numpy array
        if all_embeddings:
            all_embeddings = torch.cat(all_embeddings, dim=0).cpu().numpy()

        print(f"Saving embeddings to {save_path}...")
        np.save(save_path, all_embeddings)

        return all_embeddings

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        #df_raw = df_raw[['date'] + cols + [self.target]]
        # print(cols)
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len
        
        if self.features == 'M' or self.features == 'MS' or self.features == 'S':
            cols_data = df_raw.columns[1:2]
            df_data = df_raw[cols_data]
            cols_txt =  df_raw.columns[-1:]
            curr_text = df_raw[cols_txt]

        curr_text = self.__encoder__(curr_text)

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # After we get data, we do the stl resolve
        col_date = df_raw.columns[:1]
        df_time = df_raw[col_date]
        data_raw = pd.DataFrame.join(df_time, pd.DataFrame(data))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw)

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            data, mask = self.context_extractor.context_loader(data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(data)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        self.data_text = curr_text[border1:border2]
        self.trend_stamp = trend_stamp[border1:border2]
        self.seasonal_stamp = seasonal_stamp[border1:border2]
        self.resid_stamp = resid_stamp[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index % self.tot_len
        
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end, :]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            seq_x = self.data_x[s_begin:s_end, -1:]
            seq_y = self.data_y[r_begin:r_end, -1:]
            text_x = self.data_text[s_begin:s_end, :]
            seq_x_mark = self.data_stamp[s_begin:s_end]
            seq_y_mark = self.data_stamp[r_begin:r_end]
            seq_trend = self.trend_stamp[s_begin:s_end, -1:]
            seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
            seq_resid = self.resid_stamp[s_begin:s_end, -1:]
            mask = self.mask[s_begin:s_end, -1:]
        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        return all_lens

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
    

class Dataset_Item(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='PTF_new.csv',
                 target='OT', scale=True, timeenc=0, freq='m', 
                 percent=100, data_name = 'PTF', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[0,0,0,0,1],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST",target_num=1):
        #
        Num_DICT = {"BJAQ": 12, "traffic_context": 36, "Sale1":2660, "Sale2":500, "Sale3":26, }
        Group_DICT = {"BJAQ": 35064, "traffic_context":1261, "Sale1":143, "Sale2":1826, "Sale3":40}
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.flag = flag

        self.num_items = Num_DICT[data_name]
        self.group_size = Group_DICT[data_name]
        
        
        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name
        
        self.__read_data__()
        self.__get_sample__()

        self.enc_in = self.data_x.shape[-1]
        # print("self.enc_in = {}".format(self.enc_in))
        # print("self.data_x = {}".format(self.data_x.shape))

    def __get_sample__(self):
        self.samples = []
        for i in range(self.num_items_curr):
            item_start = i * self.data_group_size
            item_end = (i + 1) * self.data_group_size

            # Sliding window within each group
            for j in range(item_start, item_end - self.seq_len - self.pred_len + 1):
                seq_x_start = j
                seq_x_end = j + self.seq_len
                seq_y_start = seq_x_end - self.label_len
                seq_y_end = seq_y_start + self.label_len + self.pred_len
                self.samples.append((seq_x_start, seq_x_end, seq_y_start, seq_y_end, i))
        return 0

    def stl_resolve(self, data_raw, data_name, K, L):
        """
        STL Global Decomposition for multiple variables (without 'variable' column)
        
        Args:
            data_raw: DataFrame with shape [K*L, 1+M] (no 'variable' column).
            data_name: Name of the dataset.
            K: Number of variables.
            L: Number of time steps for each variable.
        """
        self.data_name = data_name
        save_stl = stl_position + self.data_name
        if self.flag == "val":
            save_stl = save_stl + "/val_" + str(self.seq_len)
        elif self.flag == "test":
            save_stl = save_stl + "/test_" + str(self.seq_len)
        else:
            save_stl = save_stl + "/train_" + str(self.seq_len)
        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'

        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)
            
            # Initialize tensors to store results
            n, m = data_raw.shape
            trend_stamp = torch.zeros([n, m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([n, m], dtype=torch.float32)
            resid_stamp = torch.zeros([n, m], dtype=torch.float32)

            for k in tqdm(range(K), desc="Processing variables"):
                start_idx = k * L
                end_idx = (k + 1) * L
                group = data_raw.iloc[start_idx:end_idx]  # Extract the time series for variable k

                cols = group.columns  # Get feature columns
                for i, col in enumerate(cols):
                    df = group[col]
                    if 'weather' in self.data_name:
                        res = STL(df, period=24 * 6).fit()
                    elif 'ill' in self.data_name:
                        res = STL(df, period=7).fit()
                    elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'PTF' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'BJAQ' in self.data_name or 'Sale1' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'Sale2' in self.data_name or 'Sale3' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'traffic_context' in self.data_name:
                        res = STL(df, period=24 * 4).fit()
                    else:
                        res = STL(df, period=24 * 2).fit()

                    # Store the results in the correct indices
                    trend_stamp[start_idx:end_idx, i] = torch.tensor(res.trend.values, dtype=torch.float32)
                    seasonal_stamp[start_idx:end_idx, i] = torch.tensor(res.seasonal.values, dtype=torch.float32)
                    resid_stamp[start_idx:end_idx, i] = torch.tensor(res.resid.values, dtype=torch.float32)

            # Save results
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
            print(f"Save stl to {self.save_stl}...")

        return trend_stamp, seasonal_stamp, resid_stamp

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        
        if len(df_raw) // self.group_size != self.num_items:
            raise Exception("Wrong Size: data lens=",len(df_raw), self.group_size, self.num_items, self.group_size*self.num_items)
        
        raw_values = df_raw.values  # shape=(N, D)
        raw_values = raw_values.reshape(self.num_items, self.group_size, -1)    # (num_items, group_size, D)
        
        num_train = int(self.group_size * 0.7)
        num_test = int(self.group_size * 0.2)
        num_vali = self.group_size - num_train - num_test
        border1s = [0, num_train - self.seq_len, self.group_size - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, self.group_size]
        #
        
        # 
        data_part = raw_values[:, border1s[0]:border2s[0], :]                    # shape = (num_items, hist_len, D)
        train_raw_data = data_part.reshape(-1, data_part.shape[-1])    # (num_items * hist_len, D)

        if self.flag=="val":
            data_part = raw_values[:, border1s[1]:border2s[1], :]
            curr_raw_data = data_part.reshape(-1, data_part.shape[-1])
        elif self.flag=="test":
            data_part = raw_values[:, border1s[2]:border2s[2], :]
            curr_raw_data = data_part.reshape(-1, data_part.shape[-1])

        if self.features == 'M' or self.features == 'MS' or self.features == 'S':
            train_data = train_raw_data[:, 1:]
            if self.flag != "train":
                curr_data = curr_raw_data[:, 1:]
        
        if self.scale:
            self.scaler.fit(train_data)
            if self.flag != "train":
                curr_data = self.scaler.transform(curr_data)
                K = self.num_items
                self.data_group_size = len(curr_data) // self.num_items
                self.num_items_curr = K
            else:
                curr_data = self.scaler.transform(train_data)
                K = self.num_items
                self.data_group_size = len(curr_data) // self.num_items
                self.num_items_curr = K
        else:
            if self.flag != "train":
                curr_data = curr_data
            else:
                curr_data = train_data

        if self.flag != "train":
            df_stamp = curr_raw_data[:,0:1]
        else:
            df_stamp = train_raw_data[:,0:1]

        df_stamp = pd.DataFrame(df_stamp, columns=["date"]) 
        df_stamp['date'] = pd.to_datetime(df_stamp['date']) 

        data_raw = pd.DataFrame.join(df_stamp, pd.DataFrame(curr_data[:,-1:]))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, data_name=self.data_name, K=K, L=self.group_size)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            curr_data, mask = self.context_extractor.context_loader(curr_data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(curr_data)
        
        self.data_x = curr_data
        self.data_y = curr_data
        self.data_stamp = data_stamp

        self.data_text = np.zeros((curr_data.shape[0], 768))
        self.trend_stamp = trend_stamp
        self.seasonal_stamp = seasonal_stamp
        self.resid_stamp = resid_stamp

    def __getitem__(self, index):
        s_begin, s_end, r_begin, r_end, i = self.samples[index]
        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            if self.cov_mode=="FULL":
                seq_x = self.data_x[s_begin:s_end, feat_id:feat_id+1]
                seq_y = self.data_y[r_begin:r_end, feat_id:feat_id+1]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_resid = self.resid_stamp[s_begin:s_end, feat_id:feat_id+1]
                mask = self.mask[s_begin:s_end, feat_id:feat_id+1]
            else:
                seq_x = self.data_x[s_begin:s_end, -1:]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end, -1:]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        #all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        all_lens = len(self.samples)
        return all_lens

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_CGTSF(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='PTF_new.csv',
                 target='OT', scale=True, timeenc=0, freq='m', 
                 percent=100, data_name = 'PTF', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[0,0,0,0,1],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST",target_num=1):
        #
        HIST_DICT = {"PTF": 120, "LEU": 240, "MSPG": 480}
        PRED_DICT = {"PTF": 24,  "LEU": 48,  "MSPG": 96}
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.flag = flag

        self.hist_len = HIST_DICT[data_name]
        self.pred_len = PRED_DICT[data_name]
        self.group_size = self.hist_len + self.pred_len
        
        
        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name
        
        self.__read_data__()
        self.__get_sample__()

        self.enc_in = self.data_x.shape[-1]
        # print("self.enc_in = {}".format(self.enc_in))
        # print("self.data_x = {}".format(self.data_x.shape))

    def __get_sample__(self):
        self.samples = []
        
        for i in range(self.num_items_curr):
            item_start = i * self.data_group_size
            item_end = (i + 1) * self.data_group_size
            for j in range(item_start, item_end - self.seq_len - self.pred_len + 1):
                seq_x_start = j
                seq_x_end = j + self.seq_len
                seq_y_start = seq_x_end - self.label_len
                seq_y_end = seq_y_start + self.label_len + self.pred_len
                self.samples.append((seq_x_start, seq_x_end, seq_y_start, seq_y_end, i))
        return 0

    def stl_resolve(self, data_raw, data_name, K, L):
        """
        STL Global Decomposition for multiple variables (without 'variable' column)
        
        Args:
            data_raw: DataFrame with shape [K*L, 1+M] (no 'variable' column).
            data_name: Name of the dataset.
            K: Number of variables.
            L: Number of time steps for each variable.
        """
        self.data_name = data_name
        save_stl = stl_position + self.data_name
        if self.flag != "train":
            save_stl = save_stl + "/test_" + str(self.seq_len) + "_" + str(self.pred_len)
        else:
            save_stl = save_stl + "/train_" + str(self.seq_len) + "_" + str(self.pred_len)
        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'

        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)
            
            # Initialize tensors to store results
            n, m = data_raw.shape
            trend_stamp = torch.zeros([n, m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([n, m], dtype=torch.float32)
            resid_stamp = torch.zeros([n, m], dtype=torch.float32)

            for k in tqdm(range(K), desc="Processing variables"):
                start_idx = k * L
                end_idx = (k + 1) * L
                group = data_raw.iloc[start_idx:end_idx]  # Extract the time series for variable k

                cols = group.columns  # Get feature columns
                for i, col in enumerate(cols):
                    df = group[col]
                    if 'weather' in self.data_name:
                        res = STL(df, period=24 * 6).fit()
                    elif 'ill' in self.data_name:
                        res = STL(df, period=7).fit()
                    elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'PTF' in self.data_name:
                        res = STL(df, period=24).fit()
                    elif 'FNF' in self.data_name:
                        res = STL(df, period=24 * 2).fit()
                    else:
                        res = STL(df, period=24 * 2).fit()

                    # Store the results in the correct indices
                    trend_stamp[start_idx:end_idx, i] = torch.tensor(res.trend.values, dtype=torch.float32)
                    seasonal_stamp[start_idx:end_idx, i] = torch.tensor(res.seasonal.values, dtype=torch.float32)
                    resid_stamp[start_idx:end_idx, i] = torch.tensor(res.resid.values, dtype=torch.float32)

            # Save results
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
            print(f"Save stl to {self.save_stl}...")

        return trend_stamp, seasonal_stamp, resid_stamp

    def __encoder__(self, df, batch_size=8, max_length=512, model_name="bert-base-uncased"):
        """
        Encode a DataFrame with a single column "Text" to a numpy ndarray of shape [L, 768].

        Parameters:
        - df: DataFrame with a single column "Text"
        - batch_size: Number of texts to process in one batch
        - max_length: Maximum token length for BERT model input
        - model_name: Name of the pretrained BERT model

        Returns:
        - ndarray of shape [L, 768] with encoded embeddings
        """
        #
        save_path = 'context/' + self.data_name + '/c_text.npy'
        if os.path.isfile(save_path):
            print(f"Loading embeddings from {save_path}...")
            return np.load(save_path)

        # Load tokenizer and model
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name).to('cuda')


        if isinstance(df, np.ndarray):
            df = pd.DataFrame(df, columns=["Text"])
        
        # Preprocess the text
        texts = df["Text"].tolist()
        texts = [re.sub(r"[^a-zA-Z0-9 ]+", "", text) for text in texts]

        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to('cuda')

            with torch.no_grad():
                outputs = model(**inputs)

            # Extract [CLS] token embeddings (sentence-level representation)
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(batch_embeddings)

        # Concatenate all embeddings and convert to numpy array
        if all_embeddings:
            all_embeddings = torch.cat(all_embeddings, dim=0).cpu().numpy()

        print(f"Saving embeddings to {save_path}...")
        np.save(save_path, all_embeddings)

        return all_embeddings

    def __read_data__(self):
        self.scaler = StandardScaler()
        data_path = self.data_path.replace(".csv", "_data.csv")
        txt_path = self.data_path.replace(".csv", "_text.csv")
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          data_path))
        df_text = pd.read_csv(os.path.join(self.root_path,
                                          txt_path))
        df_text = df_text[["Text"]].values

        self.num_items = len(df_raw) // self.group_size
        
        raw_values = df_raw.values  # shape=(N, D)
        raw_values = raw_values.reshape(self.num_items, self.group_size, -1)    # (num_items, group_size, D)
        
        # 
        data_part = raw_values[:, :self.hist_len, :]                    # shape = (num_items, hist_len, D)
        train_raw_data = data_part.reshape(-1, data_part.shape[-1])    # (num_items * hist_len, D)

        if self.flag!="train":
            # shape = (num_items, seq_len + pred_len, D)
            start_idx = self.hist_len - self.seq_len
            end_idx   = self.hist_len + self.pred_len
            if start_idx < 0:
                raise ValueError(
                    f"Slice range out of bounds: hist_len({self.hist_len}) < seq_len({self.seq_len})"
                    f"causes start_idx={start_idx} < 0"
                )
            data_part = raw_values[:, start_idx : end_idx, :]
            curr_raw_data = data_part.reshape(-1, data_part.shape[-1])

        if self.features == 'M' or self.features == 'MS' or self.features == 'S':
            train_data = train_raw_data[:, 1:2]
            if self.flag != "train":
                curr_data = curr_raw_data[:, 1:2]

        curr_text = df_text
        curr_text = self.__encoder__(curr_text)
        if self.scale:
            self.scaler.fit(train_data)
            if self.flag != "train":
                curr_data = self.scaler.transform(curr_data)
                K = len(curr_data)//(self.pred_len+self.seq_len)
                self.data_group_size = (self.pred_len+self.seq_len)
                self.num_items_curr = K
            else:
                curr_data = self.scaler.transform(train_data)
                K = len(curr_data)//self.hist_len
                self.data_group_size = self.hist_len
                self.num_items_curr = K
            all_data = self.scaler.transform(df_raw.values[:,1:2])
        else:
            if self.flag != "train":
                curr_data = curr_data
            else:
                curr_data = train_data

        if self.flag != "train":
            df_stamp = curr_raw_data[:,0:1]
        else:
            df_stamp = train_raw_data[:,0:1]

        df_stamp = pd.DataFrame(df_stamp, columns=["date"])
        df_stamp['date'] = pd.to_datetime(df_stamp['date'])
        
        data_raw = pd.DataFrame.join(df_stamp, pd.DataFrame(curr_data))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, data_name=self.data_name, K=K, L=self.group_size)

        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            curr_data, mask = self.context_extractor.context_loader(curr_data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(curr_data)

        self.data_x = curr_data
        self.data_y = curr_data
        self.data_stamp = data_stamp

        self.data_text = curr_text
        self.trend_stamp = trend_stamp
        self.seasonal_stamp = seasonal_stamp
        self.resid_stamp = resid_stamp

    def __getitem__(self, index):
        s_begin, s_end, r_begin, r_end, i = self.samples[index]
        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = np.repeat(self.data_text[i:i+1, :], repeats=s_end-s_begin, axis=0)
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            seq_x = self.data_x[s_begin:s_end, -1:]
            seq_y = self.data_y[r_begin:r_end, -1:]
            text_x = np.repeat(self.data_text[i:i+1, :], repeats=s_end-s_begin, axis=0)
            seq_x_mark = self.data_stamp[s_begin:s_end]
            seq_y_mark = self.data_stamp[r_begin:r_end]
            seq_trend = self.trend_stamp[s_begin:s_end, -1:]
            seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
            seq_resid = self.resid_stamp[s_begin:s_end, -1:]
            mask = self.mask[s_begin:s_end, -1:]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        #all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        all_lens = len(self.samples)
        return all_lens

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', 
                 percent=100, data_name = 'etth2', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[1,1,1,0,0],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST",target_num=1):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name

        self.__read_data__()

        if self.cov_mode=="FULL":
            if target_num > self.data_x.shape[-1]:
                raise Exception("Target num={}, while data_x num={}".format(target_num, self.data_x.shape[-1]))
            else:
                self.target_num = target_num
        else:
            self.target_num = 1

        self.tot_len = (len(self.data_x) - self.seq_len - self.pred_len + 1)
       
    def stl_resolve(self, data_raw, data_name):
        """
        STL Global Decomposition
        """
        # self.data_name = 'etth1'
        self.data_name = data_name
        save_stl = stl_position + self.data_name   
        # save_stl = 'stl/' + 'weather'   

        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'
        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)

            [n,m] = data_raw.shape

            trend_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            resid_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)

            cols = data_raw.columns
            for i, col in enumerate(cols):
                df = data_raw[col]
                # df = df.resample(self.args.freq).mean().ffill()
                if 'weather' in self.data_name:
                    res = STL(df, period = 24*6).fit()
                elif 'ill' in self.data_name: #== :
                    res = STL(df, period = 7).fit()
                elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                    res = STL(df, period = 24).fit()
                else:
                    res = STL(df, period = 24*2).fit()

                trend_stamp[:, i] = torch.tensor(np.array(res.trend.values), dtype=torch.float32)
                seasonal_stamp[:, i] = torch.tensor(np.array(res.seasonal.values), dtype=torch.float32)
                resid_stamp[:, i] = torch.tensor(np.array(res.resid.values), dtype=torch.float32)
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
        return trend_stamp, seasonal_stamp, resid_stamp


    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        
        # After we get data, we do the stl resolve
        col_date = df_raw.columns[:1]
        df_time = df_raw[col_date]
        data_raw = pd.DataFrame.join(df_time, pd.DataFrame(data))#[border1:border2]
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, data_name=self.data_name)
        # end -dove

        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            data, mask = self.context_extractor.context_loader(data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(data)
        
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        self.data_text = np.zeros((border2-border1, 768))
        self.trend_stamp = trend_stamp[border1:border2]
        self.seasonal_stamp = seasonal_stamp[border1:border2]
        self.resid_stamp = resid_stamp[border1:border2]

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len
        
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            if self.cov_mode=="FULL":
                seq_x = self.data_x[s_begin:s_end, feat_id:feat_id+1]
                seq_y = self.data_y[r_begin:r_end, feat_id:feat_id+1]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_resid = self.resid_stamp[s_begin:s_end, feat_id:feat_id+1]
                mask = self.mask[s_begin:s_end, feat_id:feat_id+1]
            else:
                seq_x = self.data_x[s_begin:s_end, -1:]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end, -1:]
                
        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        if self.cov_mode=="FULL":
            all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.target_num
        else:
            all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        return all_lens

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', 
                 percent=100, max_len=-1, data_name = 'ettm2', train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[1,1,1,0,0],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST", target_num=1):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        # Add Context
        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name

        self.__read_data__()

        if self.cov_mode=="FULL":
            if target_num > self.data_x.shape[-1]:
                raise Exception("Target num={}, while data_x num={}".format(target_num, self.data_x.shape[-1]))
            else:
                self.target_num = target_num
        else:
            self.target_num = 1
        
        self.tot_len = (len(self.data_x) - self.seq_len - self.pred_len + 1)

    def stl_resolve(self, data_raw, data_name):
        """
        STL Global Decomposition
        """
        # self.data_name = 'etth1'
        self.data_name = data_name
        save_stl = stl_position + self.data_name   
        # save_stl = 'stl/' + 'weather'   

        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'
        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)

            [n,m] = data_raw.shape

            trend_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            resid_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)

            cols = data_raw.columns
            for i, col in enumerate(cols):
                df = data_raw[col]
                # df = df.resample(self.args.freq).mean().ffill()
                if 'weather' in self.data_name: # == 'weather':
                    res = STL(df, period = 24*6).fit()
                elif 'ill' in self.data_name:
                    res = STL(df).fit() # , period = 7 52？
                elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                    res = STL(df, period = 24).fit()
                elif 'ettm1' in self.data_name or 'ettm2' in self.data_name:
                    res = STL(df, period = 24*4).fit()
                else:
                    res = STL(df).fit()
                
                
                trend_stamp[:, i] = torch.tensor(np.array(res.trend.values), dtype=torch.float32)
                seasonal_stamp[:, i] = torch.tensor(np.array(res.seasonal.values), dtype=torch.float32)
                resid_stamp[:, i] = torch.tensor(np.array(res.resid.values), dtype=torch.float32)
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
        return trend_stamp, seasonal_stamp, resid_stamp

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        # After we get data, we do the stl resolve
        col_date = df_raw.columns[:1]
        df_time = df_raw[col_date]
        data_raw = pd.DataFrame.join(df_time, pd.DataFrame(data))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, data_name=self.data_name)

        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            data, mask = self.context_extractor.context_loader(data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(data)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        self.data_text = np.zeros((border2-border1, 768))
        self.trend_stamp = trend_stamp[border1:border2]
        self.seasonal_stamp = seasonal_stamp[border1:border2]
        self.resid_stamp = resid_stamp[border1:border2]

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len
        
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            if self.cov_mode=="FULL":
                seq_x = self.data_x[s_begin:s_end, feat_id:feat_id+1]
                seq_y = self.data_y[r_begin:r_end, feat_id:feat_id+1]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_resid = self.resid_stamp[s_begin:s_end, feat_id:feat_id+1]
                mask = self.mask[s_begin:s_end, feat_id:feat_id+1]
            else:
                seq_x = self.data_x[s_begin:s_end, -1:]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end, -1:]
        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        if self.cov_mode=="FULL":
            all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.target_num
        else:
            all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        return all_lens

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=2, freq='h',
                 percent=10, data_name = 'weather', max_len=-1, train_all=False,
                 run_mode='PreTrain', cov_mode='OT', context_mode=0, context_label=[1,1,1,0,0],
                 m5_eval_mode="private",m5_con_category="",m5_con_state="", model_name="PatchTST", target_num=1):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path
        self.data_name = data_name

        self.run_mode = run_mode
        self.cov_mode = cov_mode
        self.context_mode = context_mode
        self.context_extractor = DataContext(data_name=data_name, context_label=context_label)
        self.model_name = model_name

        self.__read_data__()

        if self.cov_mode=="FULL":
            if target_num > self.data_x.shape[-1]:
                raise Exception("Target num={}, while data_x num={}".format(target_num, self.data_x.shape[-1]))
            else:
                self.target_num = target_num
        else:
            self.target_num = 1
        
        self.tot_len = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        # self.save_stl = 'stl/' 
     

    def stl_resolve(self, data_raw):
        """
        STL Global Decomposition
        """
        
        save_stl = stl_position +  self.data_name   
        # save_stl = 'stl/' + 'weather'   

        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'
        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)

            [n,m] = data_raw.shape

            trend_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            resid_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)

            cols = data_raw.columns
            for i, col in enumerate(cols):
                df = data_raw[col]
                # df = df.resample(self.args.freq).mean().ffill()
                
                
                if 'weather' in self.data_name: # == 'weather':
                    res = STL(df, period = 24*6).fit()
                elif 'ill' in self.data_name:
                    res = STL(df).fit() # , period = 7 52？
                elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                    res = STL(df, period = 24).fit()
                elif 'ettm1' in self.data_name or 'ettm2' in self.data_name:
                    res = STL(df, period = 24*4).fit()
                elif 'traffic' in self.data_name  or 'electricity' in self.data_name:
                    res = STL(df, period = 24).fit()
                else:
                    res = STL(df).fit()
                
                trend_stamp[:, i] = torch.tensor(np.array(res.trend.values), dtype=torch.float32)
                seasonal_stamp[:, i] = torch.tensor(np.array(res.seasonal.values), dtype=torch.float32)
                resid_stamp[:, i] = torch.tensor(np.array(res.resid.values), dtype=torch.float32)
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
        return trend_stamp, seasonal_stamp, resid_stamp

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        # print(cols)
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            self.target_scaler.fit(train_data.values[:, -1:])
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # After we get data, we do the stl resolve
        col_date = df_raw.columns[:1]
        df_time = df_raw[col_date]
        data_raw = pd.DataFrame.join(df_time, pd.DataFrame(data))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw)

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        self.timeenc = 2
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
        elif self.timeenc == 2:
            df_stamp['timestamp'] = pd.to_datetime(df_stamp['date']).astype('int64') // 10**9
            data_stamp = df_stamp[['timestamp']].values  # shape: [N, 1]

        if self.context_mode:
            df_stamp = df_raw[['date']]
            df_stamp['date'] = pd.to_datetime(df_stamp.date)
            data, mask = self.context_extractor.context_loader(data, df_stamp)
            self.mask = mask
        else:
            self.mask = np.ones_like(data)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        self.data_text = np.zeros((border2-border1, 768))
        self.trend_stamp = trend_stamp[border1:border2]
        self.seasonal_stamp = seasonal_stamp[border1:border2]
        self.resid_stamp = resid_stamp[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len
        
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        #
        if self.context_mode==1:
            if self.cov_mode=="FULL":
                raise Exception("Not Realize")
            else:
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end]
        else:
            if self.cov_mode=="FULL":
                seq_x = self.data_x[s_begin:s_end, feat_id:feat_id+1]
                seq_y = self.data_y[r_begin:r_end, feat_id:feat_id+1]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, feat_id:feat_id+1]
                seq_resid = self.resid_stamp[s_begin:s_end, feat_id:feat_id+1]
                mask = self.mask[s_begin:s_end, feat_id:feat_id+1]
            else:
                seq_x = self.data_x[s_begin:s_end, -1:]
                seq_y = self.data_y[r_begin:r_end, -1:]
                text_x = self.data_text[s_begin:s_end]
                seq_x_mark = self.data_stamp[s_begin:s_end]
                seq_y_mark = self.data_stamp[r_begin:r_end]
                seq_trend = self.trend_stamp[s_begin:s_end, -1:]
                seq_seasonal = self.seasonal_stamp[s_begin:s_end, -1:]
                seq_resid = self.resid_stamp[s_begin:s_end, -1:]
                mask = self.mask[s_begin:s_end, -1:]
        return seq_x, seq_y, seq_x_mark, seq_y_mark, mask, text_x, seq_trend, seq_seasonal, seq_resid

    def __len__(self):
        if self.cov_mode=="FULL":
            all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.target_num
        else:
            all_lens = (len(self.data_x) - self.seq_len - self.pred_len + 1)
        return all_lens

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)
    

class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None,
                 percent=None, train_all=False, period = 24, max_len=-1, data_name = 'weather'):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['pred']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.period = period
        self.data_name  = data_name  
        self.__read_data__()

    def stl_resolve(self, data_raw, period = 24):
        """
        STL Global Decomposition
        """
        
        save_stl = stl_position +  self.data_name   
        # save_stl = 'stl/' + 'weather'   

        self.save_stl = save_stl
        trend_pk = self.save_stl + '/trend.pk'
        seasonal_pk = self.save_stl + '/seasonal.pk'
        resid_pk = self.save_stl + '/resid.pk'
        if os.path.isfile(trend_pk) and os.path.isfile(seasonal_pk) and os.path.isfile(resid_pk):
            with open(trend_pk, 'rb') as f:
                trend_stamp = pickle.load(f)
            with open(seasonal_pk, 'rb') as f:
                seasonal_stamp = pickle.load(f)
            with open(resid_pk, 'rb') as f:
                resid_stamp = pickle.load(f)
        else:
            os.makedirs(self.save_stl, exist_ok=True)
            data_raw['date'] = pd.to_datetime(data_raw['date'])
            data_raw.set_index('date', inplace=True)

            [n,m] = data_raw.shape

            trend_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            seasonal_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)
            resid_stamp = torch.zeros([len(data_raw), m], dtype=torch.float32)

            cols = data_raw.columns
            for i, col in enumerate(cols):
                df = data_raw[col]
                
                if 'weather' in self.data_name: # == 'weather':
                    res = STL(df, period = 24*6).fit()
                elif 'ill' in self.data_name:
                    res = STL(df).fit() # 
                elif 'etth1' in self.data_name or 'etth2' in self.data_name:
                    res = STL(df, period = 24).fit()
                elif 'ettm1' in self.data_name or 'ettm2' in self.data_name:
                    res = STL(df, period = 24*4).fit()
                elif 'traffic' in self.data_name  or 'electricity' in self.data_name:
                    res = STL(df, period = 24).fit()
                else:
                    res = STL(df, period = period).fit()
                
                trend_stamp[:, i] = torch.tensor(np.array(res.trend.values), dtype=torch.float32)
                seasonal_stamp[:, i] = torch.tensor(np.array(res.seasonal.values), dtype=torch.float32)
                resid_stamp[:, i] = torch.tensor(np.array(res.resid.values), dtype=torch.float32)
            with open(trend_pk, 'wb') as f:
                pickle.dump(trend_stamp, f)
            with open(seasonal_pk, 'wb') as f:
                pickle.dump(seasonal_stamp, f)
            with open(resid_pk, 'wb') as f:
                pickle.dump(resid_stamp, f)
        return trend_stamp, seasonal_stamp, resid_stamp


    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        border1 = 0 #len(df_raw) - self.seq_len
        border2 = int(0.1*len(df_raw)) - self.seq_len + 1

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)
        
        col_date = df_raw.columns[:1]
        df_time = df_raw[col_date]
        data_raw = pd.DataFrame.join(df_time, pd.DataFrame(data))
        trend_stamp, seasonal_stamp, resid_stamp = self.stl_resolve(data_raw=data_raw, period = self.period)
        
        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.trend_stamp = trend_stamp[border1:border2]
        self.seasonal_stamp = seasonal_stamp[border1:border2]
        self.resid_stamp = resid_stamp[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp


    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        seq_trend = self.trend_stamp[s_begin:s_end]
        seq_seasonal = self.seasonal_stamp[s_begin:s_end]
        seq_resid = self.resid_stamp[s_begin:s_end]

        return seq_x.reshape(-1, 1), seq_y.reshape(-1, 1), seq_x_mark, seq_y_mark, seq_trend.reshape(-1, 1), seq_seasonal.reshape(-1, 1), seq_resid.reshape(-1, 1)

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_TSF(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path=None,
                 target='OT', scale=True, timeenc=0, freq='Daily',
                 percent=10, max_len=-1, train_all=False):
        
        self.train_all = train_all
        
        self.seq_len = size[0]
        self.pred_len = size[2]
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        
        self.percent = percent
        self.max_len = max_len
        if self.max_len == -1:
            self.max_len = 1e8

        self.root_path = root_path
        self.data_path = data_path
        self.timeseries = self.__read_data__()


    def __read_data__(self):
        df, frequency, forecast_horizon, contain_missing_values, contain_equal_length = convert_tsf_to_dataframe(os.path.join(self.root_path,
                                                                                                                              self.data_path))
        self.freq = frequency
        def dropna(x):
            return x[~np.isnan(x)]
        timeseries = [dropna(ts).astype(np.float32) for ts in df.series_value]
        
        self.tot_len = 0
        self.len_seq = []
        self.seq_id = []
        for i in range(len(timeseries)):
            res_len = max(self.pred_len + self.seq_len - timeseries[i].shape[0], 0)
            pad_zeros = np.zeros(res_len)
            timeseries[i] = np.hstack([pad_zeros, timeseries[i]])

            _len = timeseries[i].shape[0]
            train_len = _len-self.pred_len
            if self.train_all:
                border1s = [0,          0,          train_len-self.seq_len]
                border2s = [train_len,  train_len,  _len]
            else:
                border1s = [0,                          train_len - self.seq_len - self.pred_len, train_len-self.seq_len]
                border2s = [train_len - self.pred_len,  train_len,                                _len]
            border2s[0] = (border2s[0] - self.seq_len) * self.percent // 100 + self.seq_len
            # print("_len = {}".format(_len))
            
            curr_len = border2s[self.set_type] - max(border1s[self.set_type], 0) - self.pred_len - self.seq_len + 1
            curr_len = max(0, curr_len)
            
            self.len_seq.append(np.zeros(curr_len) + self.tot_len)
            self.seq_id.append(np.zeros(curr_len) + i)
            self.tot_len += curr_len
            
        self.len_seq = np.hstack(self.len_seq)
        self.seq_id = np.hstack(self.seq_id)

        return timeseries

    def __getitem__(self, index):
        len_seq = self.len_seq[index]
        seq_id = int(self.seq_id[index])
        index = index - int(len_seq)

        _len = self.timeseries[seq_id].shape[0]
        train_len = _len - self.pred_len
        if self.train_all:
            border1s = [0,          0,          train_len-self.seq_len]
            border2s = [train_len,  train_len,  _len]
        else:
            border1s = [0,                          train_len - self.seq_len - self.pred_len, train_len-self.seq_len]
            border2s = [train_len - self.pred_len,  train_len,                                _len]
        border2s[0] = (border2s[0] - self.seq_len) * self.percent // 100 + self.seq_len

        s_begin = index + border1s[self.set_type]
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len
        if self.set_type == 2:
            s_end = -self.pred_len

        data_x = self.timeseries[seq_id][s_begin:s_end]
        data_y = self.timeseries[seq_id][r_begin:r_end]
        data_x = np.expand_dims(data_x, axis=-1)
        data_y = np.expand_dims(data_y, axis=-1)
        # if self.set_type == 2:
        #     print("data_x.shape = {}, data_y.shape = {}".format(data_x.shape, data_y.shape))

        return data_x, data_y, data_x, data_y

    def __len__(self):
        if self.set_type == 0:
            # return self.tot_len
            return min(self.max_len, self.tot_len)
        else:
            return self.tot_len
