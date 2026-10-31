from matplotlib import pyplot as plt

from src.models.utils.model_storage import ModelStorage

"""
This script allows to plot validation loss scores of models specified in models dict
against each other on the same plot
"""

# ---------------------
# sterowanie
# model_name = 'Efficientnet'
# models = {
#     '-200_500': 'effnet_pre_hu_1e6',
#     '-200_300': 'effnet_pre_huold',
#     '100_400': 'effnet_pre_hualt'
# }
model_name = 'Resnet'
models = {
    '-200_500': 'resnet_pre_hu',
    '-200_300': 'resnet_pre_huold',
    '100_400': 'resnet_pre_hualt'
}
# ---------------------

plt.figure()

max_epochs = 0
for name in models.keys():
    data = ModelStorage.load_data(models[name])
    losses = []
    for training in data['training']:
        losses.extend(training['validation losses'])
    epochs = len(losses) + 1
    max_epochs = epochs if max_epochs < epochs else max_epochs

    plt.plot(range(1, epochs), losses, label=name)

plt.xlabel('epoch')
plt.xticks(range(1, max_epochs))
plt.ylabel('loss')
plt.title(f'{model_name} validation losses')
plt.legend()
plt.savefig(f'imaging/plots/{model_name.lower()}_losses.png')
