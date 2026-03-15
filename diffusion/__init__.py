from . import diffwind

DIFF_LIST = {
             'diffwind': diffwind
             }

def get_model(configs):
    name = configs.get('model_name')

    return DIFF_LIST.get(name).get_model(**configs.get(name))

