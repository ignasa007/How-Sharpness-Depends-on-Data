import os

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector
from torchvision import datasets
import matplotlib.pyplot as plt

from utilities import pad, compute_hvp, lanczos, train_gd
from constants import *


def compute_numerical_eigvals(inputs, labels, model, loss_type, device, n_eigs=1):
    model.zero_grad()
    parameters = parameters_to_vector(model.parameters()).detach().cpu()
    hvp_delta = lambda vector: compute_hvp(inputs, labels, model, loss_type, vector, device).detach().cpu()
    eigenvalues, _ = lanczos(tensor_matvec=hvp_delta, p=len(parameters), n_eigs=n_eigs)
    return eigenvalues.numpy()

@torch.no_grad()
def compute_theoretical_eigvals(inputs, labels, model, loss_type, device, n_eigs=1):
    L = len(list(model.parameters()))
    X_spec_norm = torch.linalg.matrix_norm(inputs, 2)
    W1_spec_norm = torch.linalg.matrix_norm(next(model.parameters()), 2)
    return 1/inputs.size(0) * (X_spec_norm.square() * W1_spec_norm.square()**(L-1)).item()


if __name__ == "__main__":

    source_name = os.path.splitext(os.path.basename(__file__))[0]

    Dataset = datasets.CIFAR10
    OUTPUT_DIM = 10
    MAX_PROP = None
    WIDTHS = (WIDE_SHALLOW_WIDTHS, NARROW_DEEP_WIDTHS)
    EPOCHS, LOG_EVERY = 50_000, 2_500
    SAVE_NAMES = ("wide-shallow", "narrow-deep")
    LR = 1e-3

    fig, axs = plt.subplots(1, len(WIDTHS), figsize=(AX_WIDTH*len(WIDTHS), AX_HEIGHT*1))
    if not hasattr(axs, "__len__"):
        axs = np.array((axs,))

    for widths, save_name, ax in zip(WIDTHS, SAVE_NAMES, axs):

        kwargs = dict(
            Dataset=Dataset, output_dim=OUTPUT_DIM, subset_size=SUBSET_SIZE,
            sigma_x=None, max_prop=MAX_PROP,
            Model=MODEL, model_kwargs=MODEL_KWARGS, widths=widths, balanced_init=True,
            act_name=ACTIVATION, act_kwargs=ACT_KWARGS,
            loss_type=MSE_LOSS, lr=LR, sgd_kwargs=SGD_KWARGS,
            epochs=EPOCHS, log_every=LOG_EVERY, device=DEVICE, seed=SEED,
            tracker_fns=(compute_numerical_eigvals, compute_theoretical_eigvals)
        )
        assets, out = train_gd(**kwargs)
        fn = f"{RESULTS}/{source_name}/{save_name}.pt"
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        torch.save(dict(kwargs=kwargs, assets=assets, out=out), fn)

        *_, numerical_eigvals, theoretical_eigvals = out
        ax.plot(
            LOG_EVERY*np.arange(0, len(numerical_eigvals)), numerical_eigvals,
            linestyle="-", linewidth=LINE_WIDTH, color="blue", label="Numerical"
        )
        ax.plot(
            LOG_EVERY*np.arange(0, len(theoretical_eigvals)), theoretical_eigvals,
            linestyle="--", linewidth=LINE_WIDTH, color="brown", label="Theoretical"
        )
        ax.tick_params(axis="both", labelsize=LABEL_SIZE)
        ax.set_xlabel("Epoch", fontsize=FONT_SIZE)

    axs[0].set_ylabel("Sharpness", fontsize=FONT_SIZE)
    axs[0].legend(fontsize=FONT_SIZE, framealpha=FRAME_ALPHA)
    fig.tight_layout()
    fn = f"{ASSETS}/{source_name}.png"
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    plt.savefig(fn)
    plt.close()
    print(f"\nPlot saved at {fn}")