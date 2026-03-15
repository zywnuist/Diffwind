# Diffwind
DiffWind is a deep learning framework based on diffusion models for generating ensemble nowcasts of 10-meter wind speed. By learning high-resolution (1 km) wind speed forecasts and their error distributions, the model produces physically consistent probabilistic predictions that effectively capture forecast uncertainty.

Brief Description of Code Structure

This project is built using PyTorch and PyTorch Lightning version 2.x, and adopts a modular design to facilitate flexible feature additions. The code structure is described as follows:

    configs: The configuration file directory, which contains the diffwind.yaml configuration file.

    datasets: The data loading module, used to load the corresponding training, validation, and test sets. Custom data loading modules can be defined for specific datasets.

    diffusion: The main directory for the diffusion model framework, which contains the stochastic diffusion module code.

    losses: The loss functions directory, which contains the loss function loading module and provides default MSE and MAE loss functions. This part adopts a modular design, allowing users to add custom loss functions by adding them to the LOSS_LIST dictionary and setting the corresponding parameters in the loss section of the configuration file.

    utils: The utility functions directory, which contains trainer.py for controlling model training, validation, and testing — this is the core part of the entire code structure. Additionally, forecast.py provides inference code, including both serial (Forecast) and parallel (ForecastDistributed) inference, designed with reference to the inference code of LDCast (http://arxiv.org/abs/2304.12891).

Training

The model training command is as follows:
bash

python main.py --model_name diffwind \
--configs configs/diffwind.yaml \ # Configuration file
--exp_name diffwind \
--mode train \ # Running mode: train, valid, or test
--loss_func mse \ # Loss function
--gpus [0,1] \ # GPU ids

The above are the common parameters for training and testing the model. For other parameters, refer to the configuration file.

After training, if you need to evaluate on the test set, simply change the --mode parameter to test and set the corresponding test_path and test_file parameters in the configuration file. Alternatively, you can use the inference script to save the results and evaluate them separately.
Inference

inference_diff.py, the inference command is used as follows:
bash

python inference_diff.py --model_name diffwind \
--configs configs/diffwind.yaml \
--exp_name diffwind_inference \
--ckpt_path diffwind.ckpt \ # Weights file for inference
--future_timesteps 6 \ # Number of frames to predict
--ensemble_members 16 \ # Number of ensemble members, default is 1. When greater than 1, parallel inference is used. ⚠️ For parallel inference, it is recommended to use multiple GPUs!
--gpus [0] \
--save {'save_dir':'/results/eval_ensembles/diffwind'}

During inference, the results are saved in netCDF format files, which contain the input, residual predictions, and final prediction results. If inference is performed on the test set, the corresponding labels are also saved in the file.
