import os
import gc
import sys
from omegaconf import OmegaConf
from tqdm.auto import tqdm

import numpy as np
import netCDF4 as nc
import torch

sys.path.append('.')
from utils import forecast_k
from datasets.cinradset_k import CINRADDataModule


def save_batch(inputs, preds, batch_index, fn_template, out_dir, sample_name, out_fn=None, targets=None, backbone=None, residual=None, dtype='f4'):
    if out_fn is None:
        out_fn = fn_template.format(batch_index=batch_index)
    out_fn = os.path.join(out_dir, out_fn)

    with nc.Dataset(out_fn, 'w') as ds:
        dim_indx = ds.createDimension("dim_indx", sample_name.shape[1])
        dim_sample = ds.createDimension("dim_sample", preds.shape[0])
        dim_channel = ds.createDimension("dim_channel", preds.shape[2])
        dim_channel2 = ds.createDimension("dim_channel2", targets.shape[2])
        dim_time_past = ds.createDimension("dim_time_past", inputs.shape[1])
        dim_time_future = ds.createDimension("dim_time_future", preds.shape[1])
        dim_h = ds.createDimension("dim_h", preds.shape[3])
        dim_w = ds.createDimension("dim_w", preds.shape[4])
        dim_member = ds.createDimension("dim_member", preds.shape[5] if preds.ndim == 6 else 1)
        var_params = {"zlib": True, "complevel": 1}

        var_fc = ds.createVariable(
            "sample_name", 'int',
            ("dim_sample", "dim_indx"),
            **var_params
        )
        var_fc[:] = sample_name

        var_fc = ds.createVariable(
            "perturbed_siva", dtype,
            (
                "dim_sample", "dim_time_future", "dim_channel", "dim_h", "dim_w", "dim_member"
            ),
            **var_params
        )
        var_fc[:] = preds[:]

        var_obs_past = ds.createVariable(
            "siva", dtype,
            ("dim_sample", "dim_time_past", "dim_channel2", "dim_h", "dim_w"),
            **var_params
        )
        var_obs_past[:] = inputs[:]

        if targets is not None:
            var_obs_future = ds.createVariable(
                "siva_forecast_error", dtype,
                ("dim_sample", "dim_time_future", "dim_channel2", "dim_h", "dim_w"),
                **var_params
            )
            var_obs_future[:] = targets[:]

        if backbone is not None:
            var_backbone_future = ds.createVariable(
                "backbone_forecasts", dtype,
                ("dim_sample", "dim_time_future", "dim_channel", "dim_h", "dim_w", "dim_member"),
                **var_params
            )
            var_backbone_future[:] = backbone

        if residual is not None:
            var_residual_future = ds.createVariable(
                "residual_forecasts", dtype,
                ("dim_sample", "dim_time_future", "dim_channel", "dim_h", "dim_w", "dim_member"),
                **var_params
            )
            var_residual_future[:] = residual[:]


def get_kwargs(kwargs):
    default = {'mode': 'train', 'strategy': 'ddp_find_unused_parameters_true', 'exp_name': 'ddpm_wind',
            'log_level': 2, 'loss_func': 'mse', 'future_timesteps': 6, 'ensemble_members': 16,
            'save': dict()}
    if kwargs is not None:
        default.update(kwargs)
    args = OmegaConf.create(default)
    return args


def forecast_demo(
    configs,
    **kwargs
):
    configs = OmegaConf.load(configs)
    kwargs = get_kwargs(kwargs)
    configs.update(kwargs)

    dataset_kwargs = configs.get('data')
    dataset_kwargs.update({'mode': configs.mode})
    datamodule = CINRADDataModule(**dataset_kwargs)

    if configs.mode in ['test']:
        dm = datamodule.test_dataloader()
    elif configs.mode in ['predict', 'inference']:
        dm = datamodule.test_dataloader()
    else:
        raise NotImplementedError(f'No support {configs.mode}!')

    template = configs.get('save', dict()).get('template', None)
    save_dir = configs.get('save', dict()).get('save_dir', None)
    out_fn = configs.get('save', dict()).get('out_fn', None)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    if configs.ensemble_members == 1:
        fc = forecast_k.Forecast(
                configs=configs,
                weights_fn=configs.ckpt_path,
                )
        for i, data in tqdm(enumerate(dm), total=len(dm)):
            if isinstance(data, list):
                inputs, targets, sample_name = data
            else:
                inputs = data
                targets = None
                sample_name = None

            if configs.use_diff:
                preds, residual = fc(inputs, targets)
            else:
                pred = fc(inputs, targets)

            save_batch(inputs.detach().cpu().numpy() if isinstance(inputs, torch.Tensor) else inputs, preds[0], i,
                       fn_template=template if template is not None else f'{configs.model_name}_ensemble_{i:04d}.nc',
                       out_dir=save_dir if save_dir is not None else '.',
                       out_fn=out_fn if out_fn is not None else f'{configs.model_name}_ensemble_{i:04d}.nc',
                       targets=targets.detach().cpu().numpy(),
                       backbone=None,
                       residual=residual,
                       sample_name=sample_name.detach().cpu().numpy().astype(np.int32)
                       )

    elif configs.ensemble_members > 1:
        fc = forecast_k.ForecastDistributed(
                configs=configs,
                weights_fn=configs.ckpt_path,
        )
        for i, data in tqdm(enumerate(dm), total=len(dm)):
            if isinstance(data, list):
                inputs, targets, sample_name = data
            else:
                inputs = data
                targets = None
                sample_name = None
            inputs = inputs.reshape((1,) + inputs.shape)
            if configs.use_diff:
                preds, residual = fc(inputs, targets, ensemble_members=configs.ensemble_members)
            else:
                preds = fc(inputs, targets, ensemble_members=configs.ensemble_members)

            inputs = inputs[0,...]
            save_batch(inputs.detach().cpu().numpy() if isinstance(inputs, torch.Tensor) else inputs, preds[0], i,
                       fn_template=template if template is not None else f'{configs.model_name}_ensemble_{i:04d}.nc',
                       out_dir=save_dir if save_dir is not None else '.',
                       out_fn=out_fn if out_fn is not None else f'{configs.model_name}_ensemble_{i:04d}.nc',
                       targets=targets.detach().cpu().numpy(),
                       backbone=None,
                       residual=residual,
                       sample_name=sample_name.detach().cpu().numpy().astype(np.int32)
                       )
    else:
        raise ValueError("ensemble_members must be > 0")


if __name__ == "__main__":
    from fire import Fire

    for i in range(torch.cuda.device_count()):
        torch.cuda.set_per_process_memory_fraction(0.95, device=i)

    Fire(forecast_demo)

