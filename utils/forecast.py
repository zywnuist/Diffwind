import gc
import contextlib

import numpy as np
import torch
import torch.multiprocessing as mp
from losses import get_loss_func
from utils.trainer import ModelTrainer


def load_model(configs):
    loss_func = get_loss_func(configs)
    return ModelTrainer(configs, loss_func=loss_func)


class Forecast:
    def __init__(
        self,
        configs,
        weights_fn,
        gpu='auto',
    ):

        self.weights_fn = weights_fn
        self.use_diff = configs.use_diff

        self.ldm = load_model(configs)
        self.ldm.load_state_dict(torch.load(weights_fn, map_location=torch.device('cpu'), weights_only=False)['state_dict'])
        self.ldm.eval()
        if gpu is not None:
            if gpu == 'auto':
                if torch.cuda.device_count() > 0:
                    self.ldm.to(device="cuda")
            else:
                self.ldm.to(device=f"cuda:{1}")
        gc.collect()

    def __call__(self, x, y):
        x = x.to(self.ldm.device)
        y = y.to(self.ldm.device)

        with contextlib.redirect_stdout(None):
            preds, res = self.ldm.sample_batch(frames_in=x, frames_gt=y)

        return preds, res


class ForecastDistributed:
    def __init__(
        self,
        configs,
        weights_fn,
    ):
        self.configs = configs
        self.future_timesteps = configs.future_timesteps

        context = mp.get_context('spawn')
        self.input_queue = context.Queue()
        self.output_queue = context.Queue()

        process_kwargs = {
            "configs": configs,
            "weights_fn": weights_fn,
        }
        self.num_procs = 1
        self.compute_procs = mp.spawn(
            _compute_process,
            args=(self.input_queue, self.output_queue, process_kwargs),
            nprocs=self.num_procs,
            join=False
        )
        # wait for worker processes to be ready
        for _ in range(self.num_procs):
            self.output_queue.get()
        gc.collect()

    def __call__(self, inputs, var_in, time_inf, ijx, ensemble_members=1):
        # print(inputs.shape)
        for (i, inputs_sample) in enumerate(inputs):
            for j in range(ensemble_members):
                self.input_queue.put((inputs_sample, var_in, time_inf, ijx, i, j))

        # build output array
        t_dim_len = inputs.shape[2] if inputs.shape[2] == self.future_timesteps else self.future_timesteps
        
        pred_shape = (inputs.shape[0], inputs.shape[1], t_dim_len, 1) + \
                      inputs.shape[4:] + (ensemble_members,)
        preds = np.empty(pred_shape)

        residual_preds = np.empty(pred_shape)

        # gather outputs from processes
        predictions_needed = inputs.shape[0] * ensemble_members
        for _ in range(predictions_needed):
            (preds_sample, res, i, j) = self.output_queue.get()
            preds[i,...,j] = preds_sample
            residual_preds[i,...,j] = res

        return preds, residual_preds

    def __del__(self):
        for _ in range(self.num_procs):
            self.input_queue.put(None)
        self.compute_procs.join()


def _compute_process(process_index, input_queue, output_queue, kwargs):
    gpu = process_index if (torch.cuda.device_count() > 0) else None
    fc = Forecast(gpu=gpu, **kwargs)
    output_queue.put("Ready") # signal process ready to accept inputs

    while (data := input_queue.get()) is not None:
        (inputs, var_in, sample, member) = data
        preds, res = fc(inputs, var_in)
        output_queue.put((preds, res, sample, member))
