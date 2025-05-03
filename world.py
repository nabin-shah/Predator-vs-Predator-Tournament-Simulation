import argparse
import torch
import torch.multiprocessing as mp
import random
import time
import pygame
from a3c import ActorCritic


class world:
    def __init__(self, player_blue, player_red):
        self.world_grid = [[list() for x in range(100)] for y in range(100)]
        self.player_blue = player_blue
        self.player_red = player_red

    def update_world_grid(self):
        self.world_grid = [[list() for x in range(100)] for y in range(100)]
        for predator in self.player_blue.predators:
            self.world_grid[predator.x][predator.y].append(predator)
        for predator in self.player_red.predators:
            self.world_grid[predator.x][predator.y].append(predator)
        for i in range(100):
            for j in range(100):
                for predator in self.world_grid[i][j]:
                    predator.vision_field = [[[0,0] for y in range(11)] for x in range(11)]
                    for x in range(11):
                        for y in range(11):
                            field = self.world_grid[(i-5+x)%100][(j-5+y)%100]
                            for prdtr in field:
                                if prdtr.myColor == predator.myColor:
                                    if prdtr.predator_id != predator.predator_id:
                                        predator.vision_field[x][y][0] += 1
                                elif prdtr.myColor != predator.myColor:
                                    predator.vision_field[x][y][1] += 1

    def get_world_grid(self):
        printed_world_grid = [[list() for x in range(100)] for y in range(100)]
        for i in range(100):
            for j in range(100):
                if len(self.world_grid[i][j]) == 0:
                    printed_world_grid[i][j].append(0)
                    printed_world_grid[i][j].append(0)
                else:
                    number_blue = 0
                    number_red = 0
                    for predator in self.world_grid[i][j]:
                        if predator.myColor == 1:
                            number_blue += 1
                        elif predator.myColor == 0:
                            number_red += 1
                    printed_world_grid[i][j].append(number_blue)
                    printed_world_grid[i][j].append(number_red)
        return printed_world_grid

    def fight(self):
        still_fighting = 1
        while still_fighting:
            still_fighting = 0
            for row in self.world_grid:
                for field in row:
                    number_blue = 0
                    number_red = 0
                    for predator in field:
                        if predator.myColor == 1:
                            number_blue += 1
                        elif predator.myColor == 0:
                            number_red += 1
                    if number_blue > 0 and number_red > 0:
                        still_fighting = 1
                        for predator in field:
                            if predator.myColor == 1:
                                predator.get_attacked(35*number_red/number_blue, 35*number_blue/number_red)
                            if predator.myColor == 0:
                                predator.get_attacked(35*number_blue/number_red, 35*number_red/number_blue)
                        number_dead_blue = 0
                        number_dead_red = 0
                        for predator in field:
                            if predator.myColor == 1:
                                if predator.health < 1:
                                    number_dead_blue += 1
                            elif predator.myColor == 0:
                                if predator.health < 1:
                                    number_dead_red += 1
                        for predator in field:
                            if predator.myColor == 1:
                                predator.eat(70*number_dead_red/number_blue)
                            if predator.myColor == 0:
                                predator.eat(70*number_dead_blue/number_red)
                        for predator in field:
                            throw = random.randint(1, 4)
                            if throw == 1:
                                predator.y -= 1 # thrown north
                            elif throw == 2:
                                predator.x += 1 # thrown east
                            elif throw == 3:
                                predator.y += 1 # thrown south
                            elif throw == 4:
                                predator.x -= 1 # thrown west
                            if predator.y == -1:
                                predator.y = 99
                            if predator.x == 100:
                                predator.x = 0
                            if predator.y == 100:
                                predator.y = 0
                            if predator.x == -1:
                                predator.x = 99
            self.player_blue.update_predator_list()
            self.player_red.update_predator_list()
            self.update_world_grid()

    def reproduce(self):
        for row in self.world_grid:
            for field in row:
                for predator in field:
                    if predator.pregnant != 0:
                        predator.pregnant += 1
                    if predator.pregnant >= 3:
                        father_DNA = predator.behaviour.getDNA(predator)
                        child_behaviour = predator.behaviour.getChildsBehaviour()
                        child_DNA = predator.behaviour.getChildsDNA(father_DNA, predator.partner_DNA)
                        x, y = predator.behaviour.getChildsPosition(predator.x, predator.y)
                        if predator.myColor == 1:
                            self.player_blue.add_new_predator(child_behaviour, child_DNA, x, y)
                        elif predator.myColor == 0:
                            self.player_red.add_new_predator(child_behaviour, child_DNA, x, y)
                        predator.pregnant = 0
                        # predator.partner = None
                        predator.partner_DNA = None
                        self.update_world_grid()
                        self.fight()
                        self.player_blue.update_predator_list()
                        self.player_red.update_predator_list()
                        self.update_world_grid()
                if len(field) == 2:
                    if field[0].myColor == field[1].myColor:
                        # if field[0].action_record[-1] == 0 and field[1].action_record[-1] == 0:
                        if len(field[0].potential_partner) == 1 and len(field[1].potential_partner) == 1:
                            if list(field[0].potential_partner.keys())[0] == field[1].predator_id and list(field[1].potential_partner.keys())[0] == field[0].predator_id:
                                field[0].potential_partner[field[1].predator_id] += 1
                                field[1].potential_partner[field[0].predator_id] += 1
                                if field[0].potential_partner[field[1].predator_id] >= 3 and field[1].potential_partner[field[0].predator_id] >= 3:
                                    if field[0].pregnant == 0 and field[1].pregnant == 0:
                                        field[0].pregnant = 1
                                        field[1].pregnant = 1
                                        # field[0].partner = field[1]
                                        # field[1].partner = field[0]
                                        field[0].partner_DNA = field[0].behaviour.getDNA(field[1])
                                        field[1].partner_DNA = field[1].behaviour.getDNA(field[0])
                            else:
                                field[0].potential_partner = dict()
                                field[1].potential_partner = dict()
                                field[0].potential_partner[field[1].predator_id] = 1
                                field[1].potential_partner[field[0].predator_id] = 1
                        else:
                            field[0].potential_partner = dict()
                            field[1].potential_partner = dict()
                            field[0].potential_partner[field[1].predator_id] = 1
                            field[1].potential_partner[field[0].predator_id] = 1
                        field[0].recover(min(10*field[0].potential_partner[field[1].predator_id], 30))
                        field[1].recover(min(10*field[1].potential_partner[field[0].predator_id], 30))

                    else:
                        field[0].potential_partner = dict()
                        field[1].potential_partner = dict()
                        self.update_world_grid()
                        self.fight()
                        self.player_blue.update_predator_list()
                        self.player_red.update_predator_list()
                        self.update_world_grid()
                else:
                    for predator in field:
                        predator.potential_partner = dict()

    def check_party_state(self):
        if len(self.player_blue.predators) == 0 and len(self.player_red.predators) == 0:
            return -1
        elif len(self.player_red.predators) == 0:
            return 1
        elif len(self.player_blue.predators) == 0:
            return 0
        else:
            return None