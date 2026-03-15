import os
import numpy as np
import netCDF4 as nc
import pandas as pd
import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader, DistributedSampler
import lightning.pytorch as pl
from datetime import datetime


class CINRADDataModule(pl.LightningDataModule):
    def __init__(self, train_path=None, train_file=None, valid_path=None, valid_file=None, test_path=None, test_file=None,
                 mode='train', mean_var=None, ratio=None,num_workers=8,
                 batch_size=8, pin_memory=True, input_idx=None, style=None, swap_ch_time=False, geo_or=False, **kwargs):
        super().__init__()

        self.train_path = train_path
        self.train_file = train_file
        self.valid_path = valid_path
        self.valid_file = valid_file
        self.test_path = test_path
        self.test_file = test_file
        self.mean_var = mean_var
        self.mode = mode

        self.ratio = ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.input_idx = input_idx
        self.style = style

        self.swap_ch_time = swap_ch_time

        self.setup()
    def setup(self, stage=None):
        if self.mode in ['train', 'training']:
            self.train = CINRADSets(self.train_path,
                                    self.train_file,
                                    self.mean_var,
                                    ratio=self.ratio, mode='train', input_idx=self.input_idx,
                                    style=self.style,
                                    swap_ch_time=self.swap_ch_time, 
                                    )
            self.valid = CINRADSets(self.valid_path,
                                    self.valid_file,
                                    self.mean_var,
                                    ratio=self.ratio, mode='valid', input_idx=self.input_idx,
                                    style=self.style,
                                    swap_ch_time=self.swap_ch_time, 
                                    )
        elif self.mode in ['test', 'testing']:
            self.test = CINRADSets(self.test_path,
                                   self.test_file,
                                   self.mean_var,
                                   ratio=self.ratio, mode='test', input_idx=self.input_idx,
                                   style=self.style,
                                   swap_ch_time=self.swap_ch_time, 
                                   )
        elif self.mode in ['predict', 'inference']:
            self.test = CINRADSets(self.valid_path,
                                   self.valid_file,
                                   ratio=self.ratio, mode='valid', input_idx=self.input_idx,
                                   style=self.style,
                                   swap_ch_time=self.swap_ch_time,
                                   )

    def train_dataloader(self):
        return DataLoader(self.train, num_workers=self.num_workers, shuffle=True, batch_size=self.batch_size,
                          pin_memory=self.pin_memory, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.valid, num_workers=self.num_workers, shuffle=False, batch_size=self.batch_size,
                          pin_memory=self.pin_memory, persistent_workers=True)
    def test_dataloader(self):
        return DataLoader(self.test, num_workers=self.num_workers, shuffle=False, batch_size=self.batch_size,
                          pin_memory=self.pin_memory, persistent_workers=True)

    @property
    def num_train_samples(self):
        return len(self.train)

    @property
    def num_val_samples(self):
        return len(self.valid)

    @property
    def num_test_samples(self):
        return len(self.test)


class CINRADSets(Dataset):
    def __init__(self, fp, fn, mvar, mode='train',
                 style='npy', it=2, ratio=None, shuffle=False, input_idx=None, swap_ch_time=False):
        super().__init__()

        self.fp = fp
        self.fn = fn
        self.mvar = mvar

        if isinstance(fn, str):
            self.samples = pd.read_csv(fn)
        elif isinstance(fn, pd.DataFrame):
            self.samples = fn
        else:
            raise ValueError(f'No support type {type(fn)}!')

        self.mode = mode
        self.style = style
        self.it = it
        self.input_idx = input_idx
        self.swap_ch_time = swap_ch_time

        if ratio is not None:
            total = self.samples.shape[0]
            nums = int(total * ratio)
            self.samples = self.samples.iloc[:nums]

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, index):
        it = self.it

        # if self.samples.shape[1] == 3:
        dt, ix, jx = self.samples.iloc[index]
        pre_dt = datetime.strptime(str(dt), '%Y%m%d%H') - pd.to_timedelta(6, unit='h')
        pre_dt = pre_dt.strftime('%Y%m%d%H:%M:%S')[0:10]

        dt2 = np.copy(dt)
        dt = str(dt)

        sample_name = np.array([int(dt2), int(ix), int(jx)])

        datas = np.load(os.path.join(f'{self.fp}', f'{dt[:]}_{ix}_{jx}.npy'), allow_pickle=True)
        data_dict = datas.item() if hasattr(datas, 'item') else datas
        
        cond_1 = data_dict['wind']
        err_wind = data_dict['wind_err']

        sample_name = torch.from_numpy(sample_name).int()

        inputs = torch.from_numpy(cond_1[:, np.newaxis]).float()
        targets = torch.from_numpy(err_wind[:, np.newaxis]).float()

        if self.mode in ['train', 'valid']:
            return inputs, targets
        else:
            return inputs, targets, sample_name

