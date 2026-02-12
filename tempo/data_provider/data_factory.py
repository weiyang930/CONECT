from tempo.data_provider.data_loader import Dataset_Monash, Dataset_Custom, Dataset_Pred, Dataset_TSF, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_CGTSF, Dataset_M5, Dataset_Item, Dataset_Toy, Dataset_AULF
from torch.utils.data import DataLoader

data_dict = {
    'custom': Dataset_Custom,
    'custom_item':Dataset_Item,
    'toy': Dataset_Toy,
    'aulf': Dataset_AULF,
    'tsf_data': Dataset_TSF,
    'ett_h': Dataset_ETT_hour,
    'cgtsf': Dataset_CGTSF,
    'm5': Dataset_M5,
    'ett_m': Dataset_ETT_minute,
    'monash': Dataset_Monash,
}


def data_provider(args, flag, drop_last_test=False, train_all=False):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    percent = args.percent
    max_len = args.max_len

    if flag == 'test':
        shuffle_flag = False
        drop_last = drop_last_test
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
        Data = Dataset_Pred
    elif flag == 'val':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    else:
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
        percent=percent,
        max_len=max_len,
        train_all=train_all,
        data_name = args.data_name,
        run_mode = args.run_mode,
        cov_mode = args.cov_mode,
        context_mode = args.context_mode,
        m5_eval_mode=args.m5_eval_mode,
        m5_con_category=args.m5_con_category,
        m5_con_state=args.m5_con_state,
        model_name=args.model,
        target_num=args.target_num
    )
    print(f"#### DataLoader for {flag}: shuffle={shuffle_flag}, drop_last={drop_last}, batch_size={batch_size}")
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
