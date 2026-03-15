import os
import numpy as np
from typing import Sequence, Union, Dict
from lightning.pytorch.utilities import grad_norm
import torch
from torch.optim import lr_scheduler
import lightning.pytorch as pl
from diffusers import (get_constant_schedule_with_warmup,
                       get_linear_schedule_with_warmup,
                       get_cosine_schedule_with_warmup)

from models import MODELS_LIST
from diffusion import get_model


class ModelTrainer(pl.LightningModule):
    def __init__(self, configs, loss_func, ignore=None, **kwargs):
        super().__init__()

        if ignore is None:
            ignore = ['loss_func']
        self.save_hyperparameters(ignore=ignore)

        self.configs = configs
        self.return_misc = self.configs.get('return_misc', True)
        self.T_out = self.configs.get(self.configs.model_name).get('T_out')
        self.save_outputs = self.configs.get('save', dict()).get('save_outputs', False)
        self._init_outputs()

        diff = self._init_diffusion()
        self.supermodel = diff

        self.eta = 1.

    def _init_outputs(self):
        self.train_outputs = {'train/total_loss':[]}
        self.valid_outputs = {'val/total_loss':[]}
        self.test_outputs = {'test/total_loss': []}

    def _init_diffusion(self):
        diff = get_model(self.configs)
        return diff

    def forward(self, frames_in, frames_gt=None, time_emb=None, compute_loss=False, mask_true=None, is_training='train'):
        
        loss = self.supermodel.predict(frames_in=frames_in, frames_gt=frames_gt,
                                       time_emb=time_emb, compute_loss=compute_loss,
                                       mask_true=mask_true, epoch=self.current_epoch,
                                       T_out=self.T_out, is_training=is_training,
                                       stage=stage, atio_epoch=ratio_epoch)

        return {'total_loss': loss}

    def training_step(self, batch, batch_idx):
        frames_in, frames_gt = batch

        train_loss = self.forward(frames_in, frames_gt=frames_gt, time_emb=time_inf, 
                                  compute_loss=True, mask_true=None, is_training='train')
        train_loss = {f'train/{key}':value for key, value in train_loss.items()}

        self.log_dict(train_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)

        for key, value in train_loss.items():
            self.train_outputs[key].append(value.detach().cpu().numpy())
        return train_loss['train/total_loss']

    def on_train_epoch_end(self):
        epoch_loss = {f'epoch_{key}': 0. for key, value in self.train_outputs.items()}
        for key, value in self.train_outputs.items():
            epoch_loss[f'epoch_{key}'] = np.mean(value)

        for key, _ in self.train_outputs.items():
            self.train_outputs[key] = []

        self.log_dict(epoch_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        frames_in, frames_gt = batch
        mask_true = torch.zeros_like(frames_gt)

        valid_loss = self.forward(frames_in, frames_gt=frames_gt, 
                                  compute_loss=True, mask_true=mask_true, is_training='valid')
        valid_loss = {f'val/{key}':value for key, value in valid_loss.items()}
        self.log_dict(valid_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        for key, value in valid_loss.items():
            self.valid_outputs[key].append(value.detach().cpu().numpy())
        return valid_loss

    def on_validation_epoch_end(self):
        epoch_loss = {f'epoch_{key}': 0. for key, value in self.valid_outputs.items()}
        for key, value in self.valid_outputs.items():
            epoch_loss[f'epoch_{key}'] = np.mean(value)

        for key, _ in self.valid_outputs.items():
            self.valid_outputs[key] = []

        epoch_loss['epoch_valid_loss'] = epoch_loss['epoch_val/total_loss']
        self.log_dict(epoch_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        frames_in, frames_gt, sample_name = batch
        mask_true = torch.zeros_like(frames_gt)

        test_loss = self.forward(frames_in, frames_gt=frames_gt, compute_loss=True, mask_true=mask_true)
        test_loss = {f'test/{key}':value for key, value in test_loss.items()}

        for key, value in test_loss.items():
            self.test_outputs[key].append(value.detach().cpu().numpy())
        self.log_dict(test_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        return test_loss

    def on_test_epoch_end(self):
        epoch_loss = {f'epoch_{key}': 0. for key, value in self.test_outputs.items()}
        for key, value in self.test_outputs.items():
            epoch_loss[f'epoch_{key}'] = np.mean(value)

        for key, _ in self.valid_outputs.items():
            self.test_outputs[key] = []

        self.log_dict(epoch_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

    @torch.no_grad()
    def predict_step(self, batch, batch_idx):
        frames_in, frames_var = batch
        preds, res = self.sample_batch(frames_in=frames_in, frames_var=frames_var)
        if self.return_misc:
            return preds, res
        else:
            return preds
        
    def detach(self, x):
        return x.detach().cpu().numpy()

    @torch.no_grad()
    def sample_batch(self, frames_in):
        
        residual, pred = self.supermodel.predict(frames_in,
                                                 compute_loss=False,
                                                 epoch=self.current_epoch,
                                                 T_out=self.T_out,
                                                 )
        if self.return_misc:
            return self.detach(pred), self.detach(residual)
        else:
            return self.detach(frames_in), self.detach(pred)

    def configure_optimizers(self):
        total_train_steps = self.trainer.estimated_stepping_batches
        trainable_params = list(filter(lambda p: p.requires_grad, self.supermodel.parameters()))
        warmup_steps = self.configs.train.warmup_steps
        
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.configs.train.lr,
            **self.configs.train.get(self.configs.train.get('optim'))
        )

        if self.configs.train.scheduler == 'constant':
            self.scheduler = get_constant_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
            )
        elif self.configs.train.scheduler == 'linear':
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=self.global_step,
            )
        elif self.configs.train.scheduler == 'cosine':
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps ,
                num_training_steps=total_train_steps,
            )
        elif self.configs.scheduler == 'reducelr':
            self.scheduler = lr_scheduler.ReduceLROnPlateau(self.optimizer,
                                                            mode='min',
                                                            patience=3,
                                                            factor=0.1)
        else:
            raise ValueError(
                "Invalid scheduler_type. Expected 'linear' or 'cosine', got: {}".format(
                    self.condigs.train.scheduler
            )
        )

        lr_scheduler_config = {
                    'scheduler': self.scheduler,
                    'interval': 'step',
                    'frequency': 1,
                }

        return {'optimizer': self.optimizer, 'lr_scheduler': lr_scheduler_config}

