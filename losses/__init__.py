import torch.nn as nn

LOSS_LIST = {
             'mse': nn.MSELoss,
             'mae': nn.L1Loss,
             }


class LossFunc(nn.Module):
    def __init__(self, loss_func):
        super().__init__()
        self.loss_func = loss_func

    def forward(self, preds, targets):
        loss = self.loss_func(preds, targets)

        return loss


def get_loss_func(configs):
    """get loss function to train model
    """

    if configs.mode not in ['predict', 'inference']:
        if configs.loss_func in LOSS_LIST.keys():
            loss_config = configs.loss
            loss_params = loss_config.get(configs.loss_func) if loss_config.get(configs.loss_func) is not None else {}
            loss_func = LOSS_LIST.get(configs.loss_func)(**loss_params)
        else:
            raise ValueError(f'loss function {configs.loss_func} not in {LOSS_LIST.keys()}.')

        print(f"loss function and params in configuration file: {configs.loss}")
        print(f"{configs.loss_func} loss was used to train model {configs.model_name}")
    else:
        loss_func = None
        print(f"{configs.mode} mode, no loss function")

    return LossFunc(loss_func)

