
def change_keys(ckpt, old_name=None, new_name='', mode='replace'):
    """remove the string in checkpoints keys
    :params ckpt(str): checkpoints
    :params name(str): to remove string
    """
    for key in list(ckpt.keys()):
        if mode == 'replace':
            if old_name in key:
                ckpt[key.replace(old_name, new_name)] = ckpt[key]
        elif mode == 'add':
            ckpt[new_name + key] = ckpt[key]
        else:
            raise ValueError(f'No support {mode} mode!')

        del ckpt[key]

    return ckpt

