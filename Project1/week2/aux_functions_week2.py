import torch
import matplotlib.pyplot as plt
import numpy as np


def evaluation(test_loader, name=None, model_best=None, epoch=None, device='cpu'):
    # EVALUATION
    if model_best is None:
        model_best.load_state_dict(torch.load(name, map_location=torch.device(device)))

    model_best.eval()
    loss = 0.
    N = 0.
    for indx_batch, test_batch in enumerate(test_loader):
        if isinstance(test_batch, list):
            test_batch = test_batch[0]
        test_batch = test_batch.to(device)
        loss_t = model_best.loss(test_batch)
        loss = loss + loss_t.item()
        N = N + test_batch.shape[0]
    loss = loss / N

    if epoch is None:
        print(f'FINAL LOSS: nll={loss}')
    else:
        print(f'Epoch: {epoch}, val nll={loss}')

    return loss


def samples_real(name, test_loader):
    # REAL-------
    num_x = 2
    num_y = 2
    x = next(iter(test_loader))
    if isinstance(x, list):
        x = x[0]
    x = x.detach().numpy()

    fig, ax = plt.subplots(num_x, num_y)
    for i, ax in enumerate(ax.flatten()):
        plottable_image = np.reshape(x[i], (28, 28))
        ax.imshow(plottable_image, cmap='gray')
        ax.axis('off')

    plt.savefig(name + '_real_images.pdf', bbox_inches='tight')
    plt.close()


def samples_generated(name, model_best=None, extra_name='', device='cpu'):

    # GENERATIONS-------
    if model_best is None:
        model_best.load_state_dict(torch.load(name, map_location=torch.device(device)))
    # model_best.load_state_dict(torch.load(name, map_location=torch.device(device)))
    model_best.eval()

    num_x = 2
    num_y = 2
    x = model_best.sample_data(sample_shape=(num_x * num_y,))
    x = x.detach().cpu().numpy()

    fig, ax = plt.subplots(num_x, num_y)
    for i, ax in enumerate(ax.flatten()):
        plottable_image = np.reshape(x[i], (28, 28))
        ax.imshow(plottable_image, cmap='gray')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(name + '_generated_images' + extra_name + '.svg', bbox_inches='tight', format='svg')
    plt.close()


def plot_curve(name, nll_val):
    plt.plot(np.arange(len(nll_val)), nll_val, linewidth='3')
    plt.xlabel('epochs')
    plt.ylabel('nll')
    plt.savefig(name + '_nll_val_curve.pdf', bbox_inches='tight')
    plt.close()
