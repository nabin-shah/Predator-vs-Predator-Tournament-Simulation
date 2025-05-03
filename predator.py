import argparse
import torch
import torch.multiprocessing as mp
import random
import time
import pygame
from a3c import ActorCritic

class predator_class:
    def __init__(self, color, predator_id, behaviour, health=100.0, energy=100.0):
        self.myColor = color
        self.predator_id = predator_id
        self.behaviour = behaviour
        self.health = health
        self.energy = energy
        self.potential_partner = dict()
        self.pregnant = 0
        # self.partner = None
        self.partner_DNA = None
        self.action_record = list()
        self.vision_field = None
        self.x = 0
        self.y = 0

    def start_position(self, x, y):
        self.x = x
        self.y = y

    def stay(self):
        self.energy -= 1
        self.action_record.append(0)

    def move_north(self):
        self.energy -= 3
        self.y -= 1
        if self.y == -1:
            self.y = 99
        self.action_record.append(1)
        self.potential_partner = dict()

    def move_east(self):
        self.energy -= 3
        self.x += 1
        if self.x == 100:
            self.x = 0
        self.action_record.append(2)
        self.potential_partner = dict()

    def move_south(self):
        self.energy -= 3
        self.y += 1
        if self.y == 100:
            self.y = 0
        self.action_record.append(3)
        self.potential_partner = dict()

    def move_west(self):
        self.energy -= 3
        self.x -= 1
        if self.x == -1:
            self.x = 99
        self.action_record.append(4)
        self.potential_partner = dict()

    def take_action(self):
        state_value, action_proba, log_proba, action = self.behaviour.decideOnAction(self.health, self.energy, self.pregnant, self.vision_field)
        if action == 0:
            self.stay()
        elif action == 1:
            self.move_north()
        elif action == 2:
            self.move_east()
        elif action == 3:
            self.move_south()
        elif action == 4:
            self.move_west()
        return state_value, action_proba, log_proba, action

    def eat(self, food_energy, round_recovery=False):
        previous_energy = self.energy
        self.energy += food_energy
        if self.energy > 100:
            self.energy = 100.0

    def get_attacked(self, damage_taken, damage_given):
        self.health -= damage_taken
        self.action_record.append(5)
        self.potential_partner = dict()

    def recover(self, HP, round_recovery=False):
        previous_health = self.health
        self.health += HP
        if self.health > 100:
            self.health = 100.0