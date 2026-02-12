import os
import pickle
import pandas as pd
import numpy as np
from tempo.data_provider.context_time import ContextTimeFeatures
from tempo.data_provider.context_incontext import ContextInconFeatures
from tempo.data_provider.context_covarite import ContextCovFeatures

class DataContext():
    def __init__(self, data_name="default", context_label=None):
        """
        Initialize the DataFrame Concatenator.
        """
        self.data_name = data_name
        self.save_stl = 'context2/' + self.data_name
        self.context_label = context_label or [0, 0, 0, 0, 0]

        # Feature dimensions
        self.N_time = 18
        self.N_incon = 5
        self.N_cov = 5

        # Feature extractors
        self.context_time_extractor = ContextTimeFeatures(self.N_time)
        self.context_incon_extractor = ContextInconFeatures(K=self.N_incon, S=2)
        self.context_cov_extractor = ContextCovFeatures(self.N_cov)
        
        # Ensure storage directory exists
        if not os.path.exists(self.save_stl):
            os.makedirs(self.save_stl, exist_ok=True)

    def load_feature(self, extractor, file_path, df_input, feature_dim, c_label):
        if os.path.isfile(file_path) and self.data_name!="M5":
            with open(file_path, 'rb') as f:
                features = pickle.load(f)
            print(f">>{file_path} Loaded!")
        else:
            if c_label==0:
                extractor.load_dataframe(df_input)
                features = extractor.generate()
            elif c_label==1:
                features = extractor.generate(df_input)
            elif c_label==2:
                features = extractor.generate(df_input)
            with open(file_path, 'wb') as f:
                pickle.dump(features, f)
            print(f">>{file_path} Saved!")
        if features.shape[1] != feature_dim:
            raise Exception(f"Feature Load Error: {feature_dim} needed, but {features.shape[1]} provided.")
        return features

    def Get_Cov_fea(self, df):
        if self.data_name in ["M5","PTF","LEU","MSPG","AULF","Toy"]:
            con_flag=False
            df_cov=None
        elif self.data_name == "BitCoin":
            con_flag=True
            df_cov=df.iloc[:, :13]  # 13 cov + 4 context
        elif self.data_name == "BJAQ":
            con_flag=True
            df_cov=df.iloc[:, :5]  # 5 cov
        elif self.data_name == "traffic_context":
            con_flag=True
            df_cov=df.iloc[:, :9]  # 9 cov
        else:
            con_flag=True
            df_cov = df.iloc[:, :-1]
        return con_flag, df_cov

    def context_loader(self, df, df_date):
        col_names = [f"col_{i}" for i in range(df.shape[1])]
        df = pd.DataFrame(df, columns=col_names)
        #
        L, _ = df.shape
        MASK = []
        df_target = df.iloc[:, -1]

        # Time Features
        if True:
            ctime_pk = os.path.join(self.save_stl, 'c_time.pk')
            df_time_features = self.load_feature(self.context_time_extractor, ctime_pk, df_date, self.N_time, 0)
            MASK += [1] * self.N_time

        # Incontext Features
        if True:
            cincon_pk = os.path.join(self.save_stl, 'c_incon.pk')
            df_incon_features = self.load_feature(self.context_incon_extractor, cincon_pk, df_target, self.N_incon, 1)
            MASK += [1] * self.N_incon

        
        # Covariate Features
        con_flag, df_cov = self.Get_Cov_fea(df)
        print(">>>>>>>>>>>>con_flag=",con_flag, " |  self.data_name=", self.data_name)
        if con_flag:
            ccov_pk = os.path.join(self.save_stl, 'c_cov.pk')
            df_cov_features = self.load_feature(self.context_cov_extractor, ccov_pk, df_cov, self.N_cov, 2)
            MASK += [1] * self.N_cov
        else:
            df_cov_features = pd.DataFrame(0, index=range(L), columns=range(self.N_cov))
            MASK += [0] * self.N_cov


        if self.data_name == "BitCoin":
            df_bitcoin_features = df.iloc[:, :13+4]
            MASK += [1] * (4+13)
        else:
            df_bitcoin_features = pd.DataFrame(0, index=range(L), columns=range(4+13))
            MASK += [0] * (4+13)
        
        if self.data_name == "BJAQ":
            df_bjaq_features = df.iloc[:, 5:5+21]
            MASK += [1] * 21
        else:
            df_bjaq_features = pd.DataFrame(0, index=range(L), columns=range(21))
            MASK += [0] * 21
        
        if self.data_name == "traffic_context":
            df_traffic_features = df.iloc[:, 9:9+38]
            MASK += [1] * 38
        else:
            df_traffic_features = pd.DataFrame(0, index=range(L), columns=range(38))
            MASK += [0] * 38

        if self.data_name in ["PTF", "LEU", "MSPG", "AULF", "Toy"]:
            MASK_text = [1]
        else:
            MASK_text = [0]
        
        df_context = pd.concat([df_time_features, df_incon_features, df_cov_features, 
                            df_bitcoin_features, df_bjaq_features, df_traffic_features, df_target], axis=1)
        MASK += [1]

        MASK += MASK_text

        df_context = df_context.values
        MASK = np.tile(MASK, (len(df_context), 1))
        
        print(">>>DataContext Constructed with shape=",df_context.shape," | MASK shape=", MASK.shape)
        return df_context, MASK
