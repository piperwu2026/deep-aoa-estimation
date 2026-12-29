"""The neural network (an MLP), following Bialer, Garnett & Tirer,
"Performance Advantages of Deep Neural Networks for Angle of Arrival
Estimation", ICASSP 2019 (arXiv:1902.03569).

From one snapshot it predicts how many sources there are (1 to 4) and the angle of every source.
"""
import torch
import torch.nn as nn

PAPER_WIDTHS = (64, 64, 128, 256, 512, 1024, 2048, 256)   # neurons in each layer


class ResBlock(nn.Module):
    """One layer with a shortcut (residual connection).

    output = relu( BN(W x) + shortcut(x) )

    If the input and output sizes are equal, the shortcut just passes x on.
    Otherwise the shortcut is a small linear layer that changes the size.
    """

    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(n_in, n_out)
        self.bn = nn.BatchNorm1d(n_out)
        if n_in == n_out:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Linear(n_in, n_out, bias=False)

    def forward(self, x):
        return torch.relu(self.bn(self.fc(x)) + self.skip(x))


class AoANet(nn.Module):
    """Shared layers ("trunk") followed by 5 output parts ("heads"):

    * class_head:  4 scores, one for each possible number of sources
    * angle_heads: 4 heads with 1, 2, 3 and 4 outputs, the angles for
                   1, 2, 3 or 4 sources
    """

    def __init__(self, m_elems=20, max_sources=4, hidden=PAPER_WIDTHS, extra_inputs=1,
                 separate_classifier=False, residual=False):
        super().__init__()
        self.residual = residual
        self.m_elems = m_elems
        self.max_sources = max_sources
        n_inputs = 2 * m_elems + extra_inputs

        self.trunk = self._make_trunk(n_inputs, hidden, residual)

        # Experiment: give the classifier its own layers instead of sharing the trunk.
        if separate_classifier:
            self.class_trunk = self._make_trunk(n_inputs, hidden, residual)
        else:
            self.class_trunk = None

        last_width = hidden[-1]
        self.class_head = nn.Linear(last_width, max_sources)
        self.angle_heads = nn.ModuleList(
            [nn.Linear(last_width, k) for k in range(1, max_sources + 1)])

    @staticmethod
    def _make_trunk(n_inputs, hidden, residual=False):
        """Build the stack of layers: Linear -> BatchNorm -> ReLU, repeated."""
        layers = []
        width = n_inputs
        for h in hidden:
            if residual:
                layers.append(ResBlock(width, h))
            else:
                layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            width = h
        return nn.Sequential(*layers)

    def forward(self, x):
        """Returns
        logits: shape (batch, 4), scores for 1, 2, 3, 4 sources
        angles: shape (batch, 4, 4). Row k-1 holds the k angles of the
                head for k sources (scaled to [-1, 1]); the rest is 0.
        """
        features = self.trunk(x)

        if self.class_trunk is None:
            logits = self.class_head(features)
        else:
            logits = self.class_head(self.class_trunk(x))

        angles = x.new_zeros(x.shape[0], self.max_sources, self.max_sources)
        for i, head in enumerate(self.angle_heads):
            angles[:, i, : i + 1] = head(features)
        return logits, angles

    @torch.no_grad()
    def predict(self, x, half_fov=25.0):
        """Use the model: guess the number of sources and their angles (degrees).

        Returns k_hat (number of sources) and angles. In row b only the
        first k_hat[b] angles are used.
        """
        self.eval()
        logits, angles = self(x)
        k_idx = logits.argmax(dim=1)                      # most likely class
        chosen = select_head(angles, k_idx) * half_fov    # back to degrees
        return k_idx + 1, chosen


def select_head(angles, k_idx):
    """For every sample, take the angles from the head of class k_idx."""
    rows = torch.arange(angles.shape[0], device=angles.device)
    return angles[rows, k_idx]
