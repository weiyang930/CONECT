import pandas as pd
import numpy as np
import os

class M5_Split():
    def __init__(self, root_path, model_name, seq_len=366, eval_mode="private", con_category="", con_state="", data_type="train_test"):
        super(M5_Split, self).__init__()
        self.con_category = con_category
        self.con_state = con_state
        self.flag = self.get_flag()
        self.root_path = root_path  # "./dataset/m5/"
        self.save_path = self.root_path + str(model_name) + "_m5_sub/" + str(self.flag)
        self.SEQ_LEN = seq_len
        self.mode = eval_mode
        self.data_type = data_type
        self.group_ids = self.get_level_id()
        self.create_data_path()

        
    def get_flag(self):
        if self.con_category == "":
            flag = "store"
        elif any(char.isdigit() for char in self.con_category):
            flag = "store_dept"
        else:
            flag = "store_cat"
        return flag

    def get_level_id(self):
        group_ids = (
            ["all_id"],
            ["state_id"],
            ["store_id"],
            ["cat_id"],
            ["dept_id"],
            ["state_id", "cat_id"],
            ["state_id", "dept_id"],
            ["store_id", "cat_id"],
            ["store_id", "dept_id"],
            ["item_id"],
            ["item_id", "state_id"],
            ["item_id", "store_id"],
        )
        return group_ids

    def create_data_path(self):
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path, exist_ok=True)
        if self.data_type == "train_test":
            self.train_path = os.path.join(self.save_path, "train_valid_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+".csv")
            self.valid_path = os.path.join(self.save_path, "test_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+".csv")
            self.test_path = os.path.join(self.save_path, "test_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+".csv")
            self.test_id_path = os.path.join(self.save_path, "test_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+"_ID.csv")
        else:
            self.train_path = os.path.join(self.save_path, "train_pure_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+".csv")
            self.valid_path = os.path.join(self.save_path, "valid_pure_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+".csv")
            self.test_path = os.path.join(self.save_path, "test_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+".csv")
            self.test_id_path = os.path.join(self.save_path, "test_seq_"+str(self.SEQ_LEN)+"_mode_"+str(self.mode)+"_ID.csv") 
        return 0

    def get_data_path(self):
        if not os.path.exists(self.test_id_path):
            raise FileNotFoundError(f"File not found: {self.test_id_path}")
        else:
            df = pd.read_csv(self.test_id_path)
            print(">>>N=",df.shape[0])
        N = df.shape[0]
        return N, self.train_path, self.valid_path, self.test_path

    def process(self):
        DATA_PATH = self.root_path
        filename1 = os.path.join(DATA_PATH, "sales_train_evaluation.csv")
        filename1_private = os.path.join(DATA_PATH, "sales_test_evaluation.csv")
        filename2 = os.path.join(DATA_PATH, "calendar.csv")
        filename3 = os.path.join(DATA_PATH, "sell_prices.csv")
        filename4 = os.path.join(DATA_PATH, "sample_submission.csv")

        if self.mode == "private":# or self.mode == "public":
            self.sample_lens = 1941 + 28
        elif self.mode == "public":
            self.sample_lens = 1941

        testdata = pd.read_csv(filename1)

        if self.mode == "private":# or self.mode == "public":
            testdata_private = pd.read_csv(filename1_private)
            testdata_private = testdata_private.iloc[:, 5:] # 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'
            testdata = pd.concat([testdata, testdata_private], axis=1)
        
        all_ids = testdata["id"].unique()
        sampled_ids = [id for id in all_ids if self.con_category in id and self.con_state in id]
        testdata = (testdata.set_index("id").loc[sampled_ids].reset_index())
        N = len(set(sampled_ids))

        data2 = pd.read_csv(filename2)
        data2 = data2.rename(columns={'d': 'time'})

        flagdata = testdata
        K = 6
        info_data = flagdata.iloc[:, :K]
        time_data = flagdata.iloc[:, K:]

        t_lens = time_data.shape[1]
        if t_lens != self.sample_lens:
            raise Exception("sample_lens=",self.sample_lens," | t_lens=",t_lens)

        start_point = 0
        train_valid_df = time_data.iloc[:, start_point:t_lens-28]
        test_df = time_data.iloc[:, -28-self.SEQ_LEN:]

        train_valid_data = pd.concat([info_data, train_valid_df], axis=1)
        test_data = pd.concat([info_data, test_df], axis=1)

        train_valid_data,data_id = self.reshape_dataframe(train_valid_data, data2)
        train_valid_data.to_csv(self.train_path, index=None)
        print(">>>>>[Train]>>>>>{} data Saved! N = {} Data Lens = {}".format(self.train_path, len(train_valid_df), len(train_valid_data)))
        
        test_data,data_id = self.reshape_dataframe(test_data, data2)
        test_data.to_csv(self.test_path, index=None)
        data_id.to_csv(self.test_id_path, index=None)
        print(">>>>>[Test]>>>>>{} data Saved! N = {} Data Lens = {}".format(self.test_path, len(test_df), len(test_data)))
        print(">>>>>[Test]>>>>>{} ID Saved! N = {} ID Lens = {}".format(self.test_id_path, len(test_df), len(data_id)))
        print(">>>>>[Test]>>>>>ID[-1]=",data_id.iloc[-1])

        if self.data_type == "train_valid_test":
            t_v_lens = train_valid_df.shape[1]
            rate = 0.9
            K_split = int(t_v_lens * rate)
            train_pure_df = train_valid_df.iloc[:, :K_split]
            valid_pure_df = train_valid_df.iloc[:, K_split-self.SEQ_LEN:]
            train_pure_data = pd.concat([info_data, train_pure_df], axis=1)
            valid_pure_data = pd.concat([info_data, valid_pure_df], axis=1)
            train_pure_data = self.reshape_dataframe(train_pure_data, data2)
            valid_pure_data = self.reshape_dataframe(valid_pure_data, data2)
            train_pure_data.to_csv(self.train_path, index=None)
            valid_pure_data.to_csv(self.valid_path, index=None)
        
        return 0
    
    def process_group(self):
        DATA_PATH = self.root_path
        filename1 = os.path.join(DATA_PATH, "sales_train_evaluation.csv")
        filename1_private = os.path.join(DATA_PATH, "sales_test_evaluation.csv")
        filename2 = os.path.join(DATA_PATH, "calendar.csv")
        filename3 = os.path.join(DATA_PATH, "sell_prices.csv")
        filename4 = os.path.join(DATA_PATH, "sample_submission.csv")

        if self.mode == "private":
            self.sample_lens = 1941 + 28
        elif self.mode == "public":
            self.sample_lens = 1941

        testdata = pd.read_csv(filename1)

        if self.mode == "private":
            testdata_private = pd.read_csv(filename1_private)
            testdata_private = testdata_private.iloc[:, 5:] # 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'
            testdata = pd.concat([testdata, testdata_private], axis=1)
        all_ids = testdata["id"].unique()
        sampled_ids = [id for id in all_ids if self.con_category in id and self.con_state in id]
        testdata = (testdata.set_index("id").loc[sampled_ids].reset_index())
        N = len(set(sampled_ids))

        data2 = pd.read_csv(filename2)
        data2 = data2.rename(columns={'d': 'time'})
        dates = list(data2["date"])

        flagdata = testdata

        if True:
            selected_group_id = self.group_ids[8]
            columns_to_sum = [col for col in flagdata.columns if col.startswith('d_')]
            if "all_id" in selected_group_id:
                summed_data = flagdata[columns_to_sum].sum().to_frame().T
                summed_data["all_id"] = "all"
                summed_data = summed_data[["all_id"] + columns_to_sum]
            else:
                summed_data = flagdata.groupby(selected_group_id)[columns_to_sum].sum().reset_index()

        K = len(selected_group_id)
        info_data = summed_data.iloc[:, :K]
        time_data = summed_data.iloc[:, K:]

        label_ids_df = pd.DataFrame()
        label_ids_df['id'] = info_data.apply(lambda row: '&'.join(row), axis=1)
        label_data = pd.concat([label_ids_df, summed_data.iloc[:, -28:]], axis=1)
        label_path = self.test_id_path.replace("ID","Labels")
        label_data.to_csv(label_path, index=None)

        t_lens = time_data.shape[1]
        if t_lens != self.sample_lens:
            raise Exception("sample_lens=",self.sample_lens," | t_lens=",t_lens)

        startpoint = 0
        train_valid_df = time_data.iloc[:, startpoint:t_lens-28]
        test_df = time_data.iloc[:, -28-self.SEQ_LEN:]
        
        train_valid_df["id"]=info_data.apply(lambda row: '&'.join(row), axis=1)
        print("train_valid_df.head=",train_valid_df.head)
        train_valid_df.to_csv("./level8_data.csv", index=None)
        raise
        dates_train = dates[startpoint:t_lens-28]
        dates_test  = dates[-28-self.SEQ_LEN:]

        def flatten_data(train_valid_df, dates_train):
            num_item = train_valid_df.shape[0]
            expanded_df = train_valid_df.stack().reset_index()
            expanded_df.columns = ['item', 'time_index', 'OT']
            expanded_df['date'] = dates_train * num_item
            res_data = expanded_df[["date","OT"]]
            return res_data

        train_valid_data = flatten_data(train_valid_df, dates_train)
        test_data = flatten_data(test_df, dates_test)

        train_valid_data.to_csv(self.train_path, index=None)
        print(">>>>>[Train]>>>>>{} data Saved! N = {} Data Lens = {}".format(self.train_path, len(train_valid_df), len(train_valid_data)))
        
        test_data.to_csv(self.test_path, index=None)
        label_ids_df.to_csv(self.test_id_path, index=None)
        print(">>>>>[Test]>>>>>{} data Saved! N = {} Data Lens = {}".format(self.test_path, len(test_df), len(test_data)))
        print(">>>>>[Test]>>>>>{} ID Saved! N = {} ID Lens = {}".format(self.test_id_path, len(test_df), len(summed_data)))
        print(">>>>>[Test]>>>>>ID[-1]=\n",label_ids_df.iloc[-1])

        return 0
    
    def reshape_dataframe(self, df, data2):
        # Extract the first columns (id, item_id, dept_id, cat_id, store_id, state_id) separately
        item_info = df[['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',]]
        
        time_series_data = df.drop(['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',], axis=1)
        melted_df = time_series_data.melt(ignore_index=False, var_name='time', value_name='OT')
        
        # Merge the identifier columns back into the melted DataFrame
        result = melted_df.reset_index().merge(item_info, left_on='index', right_index=True).drop('index', axis=1)
        
        result = result[['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'time', 'OT']]
        T_aligned = pd.merge(result, data2, on='time', how='left')

        # Select the final data fields
        #data = T_aligned[["date","id","OT"]]
        data = T_aligned[["date","OT"]]
        data_id = T_aligned[["id"]].drop_duplicates()
        return data, data_id

if __name__ == "__main__":
    root_path = "./datasets/m5/"
    m5_split = M5_Split(root_path)
    status = m5_split.process_group()
