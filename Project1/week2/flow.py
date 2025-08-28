# Code for DTU course 02460 (Advanced Machine Learning Spring) by Jes Frellsen, 2024
# Version 1.3 (2024-02-11)
# Inspiration is taken from:
# - https://github.com/jmtomczak/intro_dgm/blob/main/flows/realnvp_example.ipynb
# - https://github.com/VincentStimper/normalizing-flows/tree/master

import torch
import torch.nn as nn
import torch.distributions as td
from tqdm import tqdm
from aux_functions_week2 import evaluation, samples_generated, samples_real, plot_curve
import numpy as np
import matplotlib.pyplot as plt



class GaussianBase(nn.Module):
    def __init__(self, D):
        """
        Define a Gaussian base distribution with zero mean and unit variance.

                Parameters:
        M: [int]
           Dimension of the base distribution.
        """
        super(GaussianBase, self).__init__()
        self.D = D
        self.mean = nn.Parameter(torch.zeros(self.D), requires_grad=False)
        self.std = nn.Parameter(torch.ones(self.D), requires_grad=False)

    def forward(self):
        """
        Return the base distribution.

        Returns:
        prior: [torch.distributions.Distribution]
        """
        return td.Independent(td.Normal(loc=self.mean, scale=self.std), 1)

class MaskedCouplingLayer(nn.Module):
    def __init__(self, scale_net, translation_net, mask):
        """
        Defines a masked affine coupling layer.

        Parameters:
        - scale_net: Neural network that outputs the scale factor `s`
        - translation_net: Neural network that outputs the translation factor `t`
        - mask: Binary mask defining which features are transformed
        """
        super(MaskedCouplingLayer, self).__init__()
        self.scale_net = scale_net
        self.translation_net = translation_net
        self.mask = nn.Parameter(mask, requires_grad=False)

    def forward(self, z):
        """
        Forward transformation: z -> x.

        x = b * z + (1 - b) * (z * exp(s(b * z)) + t(b * z))

        Computes the log determinant of the Jacobian:
        log det J = sum((1 - b) * s(b * z))
        """
        # Apply mask to split variables into fixed and transformed parts
        z_masked = self.mask * z  # Features to remain unchanged

        # Compute scale and translation terms from masked input
        scale = self.scale_net(z_masked)  # Scale s(b * z)
        translation = self.translation_net(z_masked)  # Translation t(b * z)

        # Apply transformation to non-masked features
        x = self.mask * z + (1 - self.mask) * (z * torch.exp(scale) + translation)

        # Compute log determinant of Jacobian (only affected features contribute)
        log_det_J = torch.sum((1 - self.mask) * scale, dim=1)

        return x, log_det_J

    def inverse(self, x):
        """
        Inverse transformation: x -> z.

        z = b * x + (1 - b) * ((x - t(b * x)) * exp(-s(b * x)))

        Computes the log determinant of the inverse transformation:
        log det J = -sum((1 - b) * s(b * x))
        """
        # Apply mask to split variables into fixed and transformed parts
        x_masked = self.mask * x  # Features to remain unchanged

        # Compute scale and translation terms from masked input
        scale = self.scale_net(x_masked)  # Scale s(b * x)
        translation = self.translation_net(x_masked)  # Translation t(b * x)

        # Apply inverse transformation to non-masked features
        z = self.mask * x + (1 - self.mask) * ((x - translation) * torch.exp(-scale))

        # Compute log determinant of Jacobian for inverse (negative of forward)
        log_det_J = -torch.sum((1 - self.mask) * scale, dim=1)

        return z, log_det_J


class Flow(nn.Module):
    def __init__(self, base, transformations):
        """
        Define a normalizing flow model.

        Parameters:
        base: [torch.distributions.Distribution]
            The base distribution.
        transformations: [list of torch.nn.Module]
            A list of transformations to apply to the base distribution.
        """
        super(Flow, self).__init__()
        self.base = base
        self.transformations = nn.ModuleList(transformations)

    def forward(self, z):
        """
        Transform a batch of data through the flow (from the base to data).

        Parameters:
        x: [torch.Tensor]
            The input to the transformation of dimension `(batch_size, feature_dim)`
        Returns:
        z: [torch.Tensor]
            The output of the transformation of dimension `(batch_size, feature_dim)`
        sum_log_det_J: [torch.Tensor]
            The sum of the log determinants of the Jacobian matrices of the forward transformations.
        """
        sum_log_det_J = 0
        for T in self.transformations:
            x, log_det_J = T(z)
            sum_log_det_J += log_det_J
            z = x
        return x, sum_log_det_J

    def inverse(self, x):
        """
        Transform a batch of data through the flow (from data to the base).

        Parameters:
        x: [torch.Tensor]
            The input to the inverse transformation of dimension `(batch_size, feature_dim)`
        Returns:
        z: [torch.Tensor]
            The output of the inverse transformation of dimension `(batch_size, feature_dim)`
        sum_log_det_J: [torch.Tensor]
            The sum of the log determinants of the Jacobian matrices of the inverse transformations.
        """
        sum_log_det_J = 0
        for T in reversed(self.transformations):
            z, log_det_J = T.inverse(x)
            sum_log_det_J += log_det_J
            x = z
        return z, sum_log_det_J

    def log_prob(self, x):
        """
        Compute the log probability of a batch of data under the flow.

        Parameters:
        x: [torch.Tensor]
            The data of dimension `(batch_size, feature_dim)`
        Returns:
        log_prob: [torch.Tensor]
            The log probability of the data under the flow.
        """
        z, log_det_J = self.inverse(x)
        return self.base().log_prob(z) + log_det_J

    def sample_base(self, sample_shape=(1,)):
        """
        Sample from the flow.

        Parameters:
        n_samples: [int]
            Number of samples to generate.
        Returns:
        z: [torch.Tensor]
            The samples of dimension `(n_samples, feature_dim)`
        """
        z = self.base().sample(sample_shape)
        return self.forward(z)[0]

    def sample_data(self, sample_shape=(1,)):
        z = self.base().sample(sample_shape)
        x = self.forward(z)[0]
        x = x / 2 + 0.5  # Redo the transformation
        return x

    def loss(self, x):
        """
        Compute the negative mean log likelihood for the given data bath.

        Parameters:
        x: [torch.Tensor]
            A tensor of dimension `(batch_size, feature_dim)`
        Returns:
        loss: [torch.Tensor]
            The negative mean log likelihood for the given data batch.
        """
        return -torch.mean(self.log_prob(x))


def train(model, optimizer, scheduler, data_loader, epochs, device):
    """
    Train a Flow model.

    Parameters:
    model: [Flow]
       The Flow model to train.
    optimizer: [torch.optim.Optimizer]
         The optimizer to use for training.
    data_loader: [torch.utils.data.DataLoader]
            The data loader to use for training.
    epochs: [int]
        Number of epochs to train for.
    device: [torch.device]
        The device to use for training.
    """
    model.train()

    total_steps = len(data_loader) * epochs
    progress_bar = tqdm(range(total_steps), desc="Training")

    for epoch in range(epochs):
        data_iter = iter(data_loader)
        for x in data_iter:
            if isinstance(x, list):
                x = x[0]
            x = x.to(device)
            optimizer.zero_grad()
            loss = model.loss(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optimizer.step()

            # Update progress bar
            progress_bar.set_postfix(loss=f"⠀{loss.item():12.4f}", epoch=f"{epoch+1}/{epochs}", LR=f"{scheduler.get_last_lr()[0]:.6f}")
            progress_bar.update()
        scheduler.step()


# Training loop and aux functions taken from Deep Generative Models book
def training(name, max_patience, num_epochs, model, optimizer, scheduler, training_loader, val_loader, device):
    nll_val = []
    best_nll = 1000.
    patience = 0

    print(f"Name is set to: {name}")
    print(f"Training device: {device}")
    # Main loop
    total_steps = len(training_loader) * num_epochs
    progress_bar = tqdm(range(total_steps), desc="Training")
    for e in range(num_epochs):
        # TRAINING
        model.train()
        for indx_batch, batch in enumerate(training_loader):
            if isinstance(batch, list):
                batch = batch[0]
            batch = batch.to(device)
            # print(f"batch-device: {batch.device}")
            loss = model.loss(batch)

            optimizer.zero_grad()
            loss.backward(retain_graph=True)
            optimizer.step()

            # Update progress bar
            progress_bar.set_postfix(loss=f"⠀{loss.item():12.4f}", epoch=f"{e+1}/{num_epochs}", LR=f"{scheduler.get_last_lr()[0]}")
            progress_bar.update()

        scheduler.step()

        # Validation
        loss_val = evaluation(val_loader, model_best=model, epoch=e, device=device)
        nll_val.append(loss_val)  # save for plotting

        if e == 0:
            print('saved!')
            torch.save(model.state_dict(), name + '.pt')
            best_nll = loss_val
        else:
            if loss_val < best_nll:
                print('saved!')
                torch.save(model.state_dict(), name + '.pt')
                best_nll = loss_val
                patience = 0

                samples_generated(name, model, extra_name="_epoch_" + str(e), device=device)
            else:
                patience = patience + 1

        if patience > max_patience:
            break

    nll_val = np.asarray(nll_val)

    return nll_val


def checkerboard_mask(H, W, scale=1, device="cpu"):
    """
    Creates a checkerboard mask of size HxW at the given scale.

    Args:
        H (int): Height of the mask.
        W (int): Width of the mask.
        scale (int): Block size of the checkerboard (1 for pixel-wise, 2 for 2x2 blocks, etc.).
        device (str): "cpu" or "cuda" for tensor placement.

    Returns:
        torch.Tensor: A binary mask of shape (H, W).
    """
    y_indices = torch.arange(H, device=device).view(H, 1) // scale  # Integer division for blocks
    x_indices = torch.arange(W, device=device).view(1, W) // scale

    # Create checkerboard pattern
    mask = (y_indices + x_indices) % 2

    return mask.flatten().float()  # Convert to float (0s and 1s)


if __name__ == "__main__":
    import torch.utils.data
    from torchvision import datasets, transforms
    from torchvision.utils import save_image
    from torch.utils.data import DataLoader, random_split
    import ToyData
    import os

    # Parse arguments
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', type=str, default='train', choices=['train', 'sample', 'test'], help='what to do when running the script (default: %(default)s)')
    parser.add_argument('--data', type=str, default='tg', choices=['tg', 'cb', 'mnist'], help='toy dataset to use {tg: two Gaussians, cb: chequerboard} (default: %(default)s)')
    parser.add_argument('--model', type=str, default='model.pt', help='file to save model to or load model from (default: %(default)s)')
    parser.add_argument('--samples', type=str, default='samples.png', help='file to save samples in (default: %(default)s)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'], help='torch device (default: %(default)s)')
    parser.add_argument('--batch-size', type=int, default=10000, metavar='N', help='batch size for training (default: %(default)s)')
    parser.add_argument('--epochs', type=int, default=1, metavar='N', help='number of epochs to train (default: %(default)s)')
    parser.add_argument('--lr', type=float, default=1e-3, metavar='V', help='learning rate for training (default: %(default)s)')
    parser.add_argument('--p', type=float, default=20, metavar='V', help='max patience for training (default: %(default)s)')

    args = parser.parse_args()
    print('# Options')
    for key, value in sorted(vars(args).items()):
        print(key, '=', value)

    # Generate the data
    if args.data != 'mnist':
        n_data = 10_000_000
        toy = {'tg': ToyData.TwoGaussians, 'cb': ToyData.Chequerboard}[args.data]()
        train_loader = torch.utils.data.DataLoader(toy().sample((n_data,)), batch_size=args.batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(toy().sample((n_data,)), batch_size=args.batch_size, shuffle=False)
        test_loader = torch.utils.data.DataLoader(toy().sample((n_data,)), batch_size=args.batch_size, shuffle=False)
        D = next(iter(train_loader)).shape[1]       # for toy data
    else:
        # Define transform
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x + torch.rand(x.shape) / 255),
            transforms.Lambda(lambda x: (x - 0.5) * 2.0),
            transforms.Lambda(lambda x: x.flatten())
        ])

        # Load the full training dataset
        full_train_dataset = datasets.MNIST('../data/', train=True, download=True, transform=transform)

        # Define split sizes
        train_size = int(0.8 * len(full_train_dataset))  # 80% for training
        val_size = len(full_train_dataset) - train_size  # 20% for validation

        # Split the dataset
        train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

        # Create DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(
            datasets.MNIST('../data/', train=False, download=True, transform=transform),
            batch_size=args.batch_size, shuffle=False
        )

        # Print sizes to confirm
        print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_loader.dataset)}")

        D = next(iter(train_loader))[0].shape[1]

    # Define prior distribution
    print(D)
    base = GaussianBase(D)

    num_transformations = 8
    num_hidden = 2**8  # 2**10

    if args.data != 'mnist':
        # Make a mask that is 1 for the first half of the features and 0 for the second half
        mask = torch.zeros((D,))
        mask[D // 2:] = 1
    else:
        mask = checkerboard_mask(28, 28, scale=1, device=args.device)
    print(f"Mask shape: {mask.shape}")
    
    # Define transformations
    transformations = []
    for i in range(num_transformations):
        mask = (1 - mask)  # Flip the mask
        scale_net = nn.Sequential(nn.Linear(D, num_hidden), nn.LeakyReLU(),
                                  nn.Linear(num_hidden, num_hidden), nn.LeakyReLU(),
                                  nn.Linear(num_hidden, D), nn.Tanh())  # Tanh for stability?

        translation_net = nn.Sequential(nn.Linear(D, num_hidden), nn.LeakyReLU(),
                                        nn.Linear(num_hidden, num_hidden), nn.LeakyReLU(),
                                        nn.Linear(num_hidden, D))

        transformations.append(MaskedCouplingLayer(scale_net, translation_net, mask))

    # Define flow model
    model = Flow(base, transformations).to(args.device)

    # Choose mode to run
    if args.mode == 'train':
        # python flow.py train --data mnist --lr 1e-4 --model mnist_cb_2 --batch-size 64 --epochs 1000 --p 20 --device cuda
        model.load_state_dict(torch.load("Results/mnist_cb_1.pt", map_location=torch.device(args.device)))
        # Define optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

        # Train model
        # train(model, optimizer, scheduler, train_loader, args.epochs, args.device)
        result_dir = 'Results/'
        if not (os.path.exists(result_dir)):
            os.mkdir(result_dir)
        name = args.model
        nll_val = training(name=result_dir + name, max_patience=args.p, num_epochs=args.epochs, model=model, optimizer=optimizer, scheduler=scheduler,
                           training_loader=train_loader, val_loader=val_loader, device=args.device)

        # Save model
        # torch.save(model.state_dict(), args.model)

    elif args.mode == 'sample':
        model.load_state_dict(torch.load(args.model, map_location=torch.device(args.device)))

        # Generate samples
        model.eval()
        with torch.no_grad():
            samples = (model.sample_base((100000,))).cpu()

        print(torch.max(samples))
        print(torch.min(samples))
        print(samples)
        # Plot the density of the toy data and the model samples
        coordinates = [[[x, y] for x in np.linspace(*toy.xlim, 1000)] for y in np.linspace(*toy.ylim, 1000)]
        prob = torch.exp(toy().log_prob(torch.tensor(coordinates)))

        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        im = ax.imshow(prob, extent=[toy.xlim[0], toy.xlim[1], toy.ylim[0], toy.ylim[1]], origin='lower', cmap='YlOrRd')
        ax.scatter(samples[:, 0], samples[:, 1], s=1, c='black', alpha=0.5)
        ax.set_xlim(toy.xlim)
        ax.set_ylim(toy.ylim)
        ax.set_aspect('equal')
        fig.colorbar(im)
        plt.savefig(args.samples)
        plt.close()

    elif args.mode == 'test':

        # python flow.py test --data mnist --lr 1e-4 --model mnist_cb_2 --batch-size 64 --epochs 1000 --p 20 --device cuda
        model.load_state_dict(torch.load('Results/' + args.model + '.pt', map_location=torch.device(args.device)))

        # # Call after training
        # visualize_generated_samples(model)
        samples_generated(args.model, model_best=model, extra_name='', device=args.device)

        def visualize_latent_space(flow, data_loader, num_samples=1000):
            """Plots the latent space of real images."""
            with torch.no_grad():
                for batch in data_loader:
                    x, _ = batch  # Extract images
                    z, _ = flow.inverse(x[:num_samples])  # Encode to latent space
                    print(z.shape)
                    z = z.cpu().numpy()
                    break  # Only process one batch

            plt.figure(figsize=(8, 6))
            plt.scatter(z[:, 0], z[:, 1], alpha=0.5, s=1)
            plt.xlabel("z1")
            plt.ylabel("z2")
            plt.title("Latent Space of Real Images")
            plt.show()

        # Call this after training
        # visualize_latent_space(model, mnist_test_loader)

        def test_reconstruction(flow, data_loader):
            with torch.no_grad():
                for batch in data_loader:
                    x_real, _ = batch
                    x_real = x_real[:16]  # Take 16 samples

                    z, _ = flow.inverse(x_real)  # Encode
                    x_reconstructed, _ = flow.forward(z)  # Decode

                    # Visualize
                    fig, axes = plt.subplots(4, 8, figsize=(10, 5))
                    for i in range(16):
                        axes[i // 4, (i % 4) * 2].imshow(x_real[i].reshape(28, 28), cmap="gray")
                        axes[i // 4, (i % 4) * 2].axis("off")

                        axes[i // 4, (i % 4) * 2 + 1].imshow(x_reconstructed[i].reshape(28, 28), cmap="gray")
                        axes[i // 4, (i % 4) * 2 + 1].axis("off")

                    plt.show()
                    break  # Only process one batch

        # test_reconstruction(model, mnist_test_loader)

        def visualize_latent_distribution(flow, data_loader):
            """Plot a histogram of z values."""
            with torch.no_grad():
                for batch in data_loader:
                    x_real, _ = batch
                    z, _ = flow.inverse(x_real)
                    break  # Use one batch
            print(torch.max(z))
            plt.hist(z.cpu().numpy().flatten(), bins=100, density=True)
            plt.title("Latent Space Distribution")
            plt.xlabel("z values")
            plt.ylabel("Density")
            plt.show()

        # visualize_latent_distribution(model, mnist_test_loader)

        z1 = model.base().sample((1,))
        z2 = model.base().sample((1,))
        print(f"Check base sampling. Should NOT be zero: {torch.norm(z1 - z2)}")  # Should NOT be zero

        def check_for_outliers(flow, data_loader):
            with torch.no_grad():
                for batch in data_loader:
                    x_real, _ = batch
                    z, _ = flow.inverse(x_real)
                    break  # Only one batch

            max_z = torch.max(z).item()
            min_z = torch.min(z).item()
            mean_z = torch.mean(z).item()
            std_z = torch.std(z).item()

            print(f"Latent Space Stats:\nMax: {max_z}, Min: {min_z}, Mean: {mean_z}, Std: {std_z}")

            # Count extreme outliers
            num_outliers = (torch.abs(z) > 10).sum().item()  # Values greater than 10 are suspicious
            print(f"Outliers (>10 or <-10): {num_outliers}/{z.numel()} ({np.round(num_outliers/z.numel() * 100, 3)}%)")

        # check_for_outliers(model, mnist_test_loader)
