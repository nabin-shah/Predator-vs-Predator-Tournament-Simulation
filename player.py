from predator import *

import argparse
import torch
import torch.multiprocessing as mp
import random
import time
import pygame
from a3c import ActorCritic

class player:
    def __init__(self, player_id, behaviour):
        self.player_id = player_id
        self.score = 0
        self.behaviour = behaviour
        self.myColor = None
        self.predators = list()
        self.next_predator_id = None

    def reset(self):
        self.myColor = None
        self.predators = list()
        self.next_predator_id = None

    def start_new_party(self, color):
        self.reset()
        self.myColor = color
        for i in range(50):
            predator = predator_class(color, i, self.behaviour)
            self.predators.append(predator)
        self.next_predator_id = 50
        if color == 1:
            for predator in self.predators:
                predator.start_position(75, 25)
        elif color == 0:
            for predator in self.predators:
                predator.start_position(25, 75)

    def play_round(self):
        state_values = dict()
        action_probas = dict()
        log_probas = dict()
        actions = dict()
        for predator in self.predators:
            state_value, action_proba, log_proba, action = predator.take_action()
            state_values[predator.predator_id] = state_value
            action_probas[predator.predator_id] = action_proba
            log_probas[predator.predator_id] = log_proba
            actions[predator.predator_id] = action
        return state_values, action_probas, log_probas, actions

    def update_predator_list(self):
        predators_to_remove = list()
        for i in range(len(self.predators)):
            if self.predators[i].health < 1 or self.predators[i].energy < 1:
                predators_to_remove.append(i)
        for i in sorted(predators_to_remove, reverse=True):
            self.predators.pop(i)

    def add_new_predator(self, behaviour, DNA, x, y):
        predator = predator_class(self.myColor, self.next_predator_id, behaviour, DNA[0], DNA[1])
        predator.start_position(x, y)
        self.predators.append(predator)
        self.next_predator_id += 1

    def recover(self):
        for predator in self.predators:
            if len(predator.action_record) >= 1:
                if predator.action_record[-1] != 5:
                    predator.recover(2, True)
                    predator.eat(2, True)