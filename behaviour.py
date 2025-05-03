import argparse
import torch
import torch.multiprocessing as mp
import random
import time
import pygame
from a3c import ActorCritic

class model_behaviour:
    def __init__(self, local_model):
        self.local_model = local_model

    def decideOnAction(self, health, energy, pregnant, vision_field):
        state = [health, energy, pregnant]
        for x in range(11):
            for y in range(11):
                state.append(vision_field[x][y][0])
                state.append(vision_field[x][y][1])
        torch_state = torch.as_tensor(state, dtype=torch.float64)
        # Get action from the current policy
        state_value, action_proba, log_proba = self.local_model.forward(torch_state)
        # Randomly sample an action from the probability distribution
        action = torch.multinomial(action_proba, num_samples=1).item()
        return state_value, action_proba, log_proba, action

    def getDNA(self, predator):
        DNA = [predator.health, predator.energy]
        return DNA

    def getChildsDNA(self, father_DNA, partner_DNA):
        childsHealth = min(90*father_DNA[0]/100 + 10*partner_DNA[0]/100, 100.0)
        childsEnergy = min(90*father_DNA[1]/100 + 10*partner_DNA[1]/100, 100.0)
        childsDNA = [childsHealth, childsEnergy]
        return childsDNA

    def getChildsPosition(self, father_x, father_y):
        x = father_x
        y = father_y
        throw = random.randint(1, 4)
        if throw == 1:
            y -= 1 # thrown north
        elif throw == 2:
            x += 1 # thrown east
        elif throw == 3:
            y += 1 # thrown south
        elif throw == 4:
            x -= 1 # thrown west
        if y == -1:
            y = 99
        if x == 100:
            x = 0
        if y == 100:
            y = 0
        if x == -1:
            x = 99
        return x, y

    def getChildsBehaviour(self):
        return self

class random_behaviour:
    def __init__(self):
        pass

    def decideOnAction(self, health, energy, pregnant, vision_field):
        action = random.randint(0, 4)
        return 0, 0, 0, action

    def getDNA(self, predator):
        DNA = [predator.health, predator.energy]
        return DNA

    def getChildsDNA(self, father_DNA, partner_DNA):
        childsHealth = min(90*father_DNA[0]/100 + 10*partner_DNA[0]/100, 100.0)
        childsEnergy = min(90*father_DNA[1]/100 + 10*partner_DNA[1]/100, 100.0)
        childsDNA = [childsHealth, childsEnergy]
        return childsDNA

    def getChildsPosition(self, father_x, father_y):
        x = father_x
        y = father_y
        throw = random.randint(1, 4)
        if throw == 1:
            y -= 1 # thrown north
        elif throw == 2:
            x += 1 # thrown east
        elif throw == 3:
            y += 1 # thrown south
        elif throw == 4:
            x -= 1 # thrown west
        if y == -1:
            y = 99
        if x == 100:
            x = 0
        if y == 100:
            y = 0
        if x == -1:
            x = 99
        return x, y

    def getChildsBehaviour(self):
        return self