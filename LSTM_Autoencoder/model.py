"""
model.py
Model3 CAN simulation project -- LSTM Autoencoder, Step 2: model definition

A single Encoder-Decoder LSTM. Deliberately kept as simple as possible for
a first version (single-layer encoder, single-layer decoder) -- this
project's window count (463 train / 246 eval) is modest, so a small model
is the right starting point; the training script's loss curve is what
will tell us whether more capacity (more layers / larger hidden_dim) is
actually needed, rather than guessing upfront.

Architecture
------------
Encoder: LSTM(input_size=F, hidden_size=H) reads the whole [T, F] window
         and keeps only its FINAL hidden state (and cell state) -- this
         final state is the "compressed representation" of the window.

Decoder: LSTM(input_size=H, hidden_size=H) is fed the SAME compressed
         vector repeated T times as its input at every step (a standard,
         simple choice for seq2seq reconstruction -- the alternative,
         feeding the decoder's own previous output back in autoregressively,
         is more common for sequence GENERATION where the true future is
         unknown; here we already have the target sequence during training
         and reconstruction quality is what matters, not generation, so
         the repeated-vector approach is both simpler and standard for
         autoencoder-style reconstruction).

         The decoder's LSTM output at each of the T steps is then passed
         through a shared Linear layer to project back from hidden_size H
         down to the original feature_size F, producing the reconstructed
         [T, F] window.

Loss: plain MSE between the input window and its reconstruction, averaged
over all elements (time steps x features x batch). This is what both the
training loop (Step 3) and the per-window evaluation score (Step 4) are
built around.
"""

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, feature_size: int, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.feature_size = feature_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size=feature_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, feature_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, T, F]
        returns: reconstruction, same shape [batch, T, F]
        """
        batch_size, seq_len, _ = x.shape

        # ---- encode ----
        # h_n, c_n each have shape [num_layers, batch, hidden_size]; we only
        # need the LAST layer's final hidden/cell state as the "compressed
        # representation" of the whole window.
        _, (h_n, c_n) = self.encoder(x)

        # ---- decode ----
        # Repeat the final encoder hidden state as the decoder's input at
        # EVERY time step (see module docstring for why this simple
        # approach was chosen over autoregressive feeding).
        last_hidden = h_n[-1]  # [batch, hidden_size]
        decoder_input = last_hidden.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, T, hidden_size]

        # Initialize the decoder's own hidden/cell state from the encoder's
        # final state as well -- gives the decoder a meaningful starting
        # point rather than the default all-zeros initialization.
        decoder_output, _ = self.decoder(decoder_input, (h_n, c_n))  # [batch, T, hidden_size]

        # ---- project back to feature space ----
        # Linear layer is applied independently at each time step (nn.Linear
        # broadcasts over the middle [T] dimension automatically when given
        # a [batch, T, hidden_size] input).
        reconstruction = self.output_layer(decoder_output)  # [batch, T, F]

        return reconstruction


def per_window_reconstruction_error(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Utility shared by both the training script's validation pass and the
    Step 4 evaluation script: runs the model on a batch and returns ONE
    scalar MSE per window (not averaged across the whole batch), so that
    each window's individual anomaly score can be tracked and plotted
    against time later. x: [batch, T, F]. Returns: [batch] tensor.
    """
    with torch.no_grad():
        recon = model(x)
        # mean over (T, F) dims only, keep the batch dim separate
        per_window_mse = ((recon - x) ** 2).mean(dim=(1, 2))
    return per_window_mse
