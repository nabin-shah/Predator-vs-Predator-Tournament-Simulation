import torch
import torch.nn as nn
from utils import init_weights

torch.set_default_dtype(torch.float64)


class ActorCritic(nn.Module):

    def __init__(self, state_space, action_space):
        """ActorCritic algortihm.

        Args:
            state_space (int): input size of state.
            action_space (int): output size of action for policy.
        """
        super().__init__()
        self.dense1 = nn.Linear(state_space, 124)
        self.dense2 = nn.Linear(124, 124)
        self.dense3 = nn.Linear(124, 64)
        self.dense4 = nn.Linear(64, 64)
        self.dense5 = nn.Linear(64, 32)
        self.dense6 = nn.Linear(32, 32)
        self.policy = nn.Linear(32, action_space)
        self.value = nn.Linear(32, 1)
        self.apply(init_weights)

    def forward(self, state):
        """Forward propagation.

        Args:
            state (torch.nn.Tensor): state representation.
        """
        # Shared layers across actor and critic networks
        z1 = self.dense1(state)
        a1 = nn.ReLU()(z1)
        z2 = self.dense2(a1)
        a2 = nn.ReLU()(z2)
        z3 = self.dense3(a2)
        a3 = nn.ReLU()(z3)
        z4 = self.dense4(a3)
        a4 = nn.ReLU()(z4)
        z5 = self.dense5(a4)
        a5 = nn.ReLU()(z5)
        z6 = self.dense6(a5)
        a6 = nn.ReLU()(z6)

        # Softmax output for each action and its log probabilities
        logit = self.policy(a6)
        proba = nn.Softmax(dim=-1)(logit)
        log_proba = nn.LogSoftmax(dim=-1)(logit)

        # Value function
        value = self.value(a6)

        return value, proba, log_proba
