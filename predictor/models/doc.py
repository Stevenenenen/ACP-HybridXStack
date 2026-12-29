import torch
from torch import nn


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('schema') != 1 or checkpoint.get('classifier') != 'DoC':
        raise ValueError('Unsupported DoC checkpoint')
    features = checkpoint['features']
    if type(features) is not int or features < 1:
        raise ValueError('Invalid DoC checkpoint dimensions')
    model = nn.Sequential(nn.Linear(features, 250), nn.ReLU(), nn.Linear(250, 125), nn.ReLU(),
                          nn.Linear(125, 75), nn.ReLU(), nn.Linear(75, 2))
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Invalid DoC checkpoint weights')
    return model.eval()
