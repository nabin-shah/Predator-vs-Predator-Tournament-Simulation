import argparse
import torch
import torch.multiprocessing as mp
# import gym
import matplotlib.pyplot as plt

import random
import time
import pygame

from a3c import ActorCritic
from utils import log_parameter_metrics

# Parse training arguments.
parser = argparse.ArgumentParser(description='A3C')
parser.add_argument('--num_processes', type=int, default=1,
                    help='number of subprocess to spawn default(2)')
parser.add_argument('--gamma', type=float, default=0.8,
                    help='discount factor for future rewards')
parser.add_argument('--learning_rate', type=float, default=0.001,
                    help='learning rate')
parser.add_argument('--momentum', type=float, default=0.9,
                    help='momentum')
parser.add_argument('--verbose', type=bool, default=False,
                    help='log execution details')
parser.add_argument('--seed', type=int, default=42,
                    help='random seed')
parser.add_argument('--max_step', type=int, default=100,
                    help='maximum number of steps before termination')
parser.add_argument('--max_episode', type=int, default=5,
                    help='maximum number of episodes before termination')
parser.add_argument('--model_path', type=str, default='./models/',
                    help='path to save trained model')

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
        self.round_reward = 0
        self.x = 0
        self.y = 0

    def start_position(self, x, y):
        self.x = x
        self.y = y

    def get_round_reward(self):
        return self.round_reward

    def reset_round_reward(self):
        self.round_reward = 0

    def stay(self):
        self.energy -= 1
        self.round_reward -= 1
        self.action_record.append(0)

    def move_north(self):
        self.energy -= 3
        self.round_reward -= 3
        self.y -= 1
        if self.y == -1:
            self.y = 99
        self.action_record.append(1)
        self.potential_partner = dict()

    def move_east(self):
        self.energy -= 3
        self.round_reward -= 3
        self.x += 1
        if self.x == 100:
            self.x = 0
        self.action_record.append(2)
        self.potential_partner = dict()

    def move_south(self):
        self.energy -= 3
        self.round_reward -= 3
        self.y += 1
        if self.y == 100:
            self.y = 0
        self.action_record.append(3)
        self.potential_partner = dict()

    def move_west(self):
        self.energy -= 3
        self.round_reward -= 3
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
        if round_recovery == False:
            self.round_reward += ((self.energy-previous_energy) + food_energy*1000/70)

    def get_attacked(self, damage_taken, damage_given):
        self.health -= damage_taken
        self.round_reward += (damage_given - damage_taken)
        self.action_record.append(5)
        self.potential_partner = dict()

    def recover(self, HP, round_recovery=False):
        previous_health = self.health
        self.health += HP
        if self.health > 100:
            self.health = 100.0
        if round_recovery == False:
            self.round_reward += (self.health-previous_health)  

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

    def get_round_rewards(self):
        round_rewards = dict()
        for predator in self.predators:
            round_rewards[predator.predator_id] = predator.get_round_reward()
        return round_rewards

    def reset_round_rewards(self):
        for predator in self.predators:
            predator.reset_round_reward()


class party:
    def __init__(self, player_blue, player_red, local_model, args):
        self.player_blue = player_blue
        self.player_red = player_red
        self.local_model = local_model
        self.args = args
        self.world = world(player_blue, player_red)
        self.party_result = None

    def show_world(self, pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font):
        screen.fill(background_color)
        for i in range(num_rows + 1):
            pygame.draw.line(screen, line_color, (0, i * cell_size), (window_size[0], i * cell_size))
        for j in range(num_cols + 1):
            pygame.draw.line(screen, line_color, (j * cell_size, 0), (j * cell_size, window_size[1]))

        world_grid = self.world.get_world_grid()
        for i in range(num_rows):
            for j in range(num_cols):
                if world_grid[i][j][0] != 0 or world_grid[i][j][1] != 0:
                    number_dots = world_grid[i][j][0] + world_grid[i][j][1]
                    center_x = j * cell_size
                    center_y = i * cell_size
                    for k in range(world_grid[i][j][0]):
                        dot_x = center_x + random.randint(2,cell_size-1)
                        dot_y = center_y + random.randint(2,cell_size-1)
                        pygame.draw.circle(screen, (0,0,255), (dot_x, dot_y), 2)
                    for k in range(world_grid[i][j][1]):
                        dot_x = center_x + random.randint(2,cell_size-1)
                        dot_y = center_y + random.randint(2,cell_size-1)
                        pygame.draw.circle(screen, (255,0,0), (dot_x, dot_y), 2)

        font = pygame.font.Font(None, cell_size*10)

        text = font.render(str(len(self.player_blue.predators)), True, (0,0,255))
        text_rect = text.get_rect()
        text_rect.center = (300, 20)
        screen.blit(text, text_rect)

        text = font.render(str(len(self.player_red.predators)), True, (255,0,0))
        text_rect = text.get_rect()
        text_rect.center = (400, 20)
        screen.blit(text, text_rect)

        pygame.display.update()

    def start(self):
        step_rewards = []
        step_log_probas = []
        step_state_values = []

        pygame.init()
        window_size = (700, 700)
        screen = pygame.display.set_mode(window_size)
        num_rows = 100
        num_cols = 100
        cell_size = window_size[0] // num_cols
        background_color = (255, 255, 255)
        line_color = (0, 0, 0)
        font = pygame.font.Font(None, cell_size*2)
        running = True

        self.player_blue.start_new_party(1)
        self.player_red.start_new_party(0)
        self.player_blue.update_predator_list()
        self.player_red.update_predator_list()
        self.world.update_world_grid()
        self.show_world(pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font)
        # time.sleep(0.2)

        step = 1

        while self.party_result == None and running == True:

            blue_state_values, blue_action_probas, blue_log_probas, blue_actions = self.player_blue.play_round()
            red_state_values, red_action_probas, red_log_probas, red_actions = self.player_red.play_round()
            self.player_blue.update_predator_list()
            self.player_red.update_predator_list()
            self.world.update_world_grid()
            self.show_world(pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font)
            # time.sleep(0.2)

            self.world.fight()
            self.player_blue.update_predator_list()
            self.player_red.update_predator_list()
            self.world.update_world_grid()
            self.show_world(pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font)
            # time.sleep(0.2)

            self.world.reproduce()
            self.player_blue.update_predator_list()
            self.player_red.update_predator_list()
            self.world.update_world_grid()
            self.show_world(pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font)
            # time.sleep(0.2)

            self.player_blue.recover()
            self.player_red.recover()
            blue_round_rewards = self.player_blue.get_round_rewards()
            red_round_rewards = self.player_red.get_round_rewards()
            self.player_blue.reset_round_rewards()
            self.player_red.reset_round_rewards()
            self.player_blue.update_predator_list()
            self.player_red.update_predator_list()
            self.world.update_world_grid()
            self.show_world(pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font)
            # time.sleep(0.2)

            self.party_result = self.world.check_party_state()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            step += 1
            if step > self.args.max_step:
                running = False

            for predator_id in blue_actions:
                step_log_probas.append(blue_log_probas[predator_id][blue_actions[predator_id]])
                step_state_values.append(blue_state_values[predator_id])
            # for predator_id in red_actions:
            #     step_log_probas.append(red_log_probas[predator_id][red_actions[predator_id]])
            #     step_state_values.append(red_state_values[predator_id])

            if running == False:
                self.party_result = -1

            elif self.party_result == None:
                for predator_id in blue_actions:
                    if predator_id in blue_round_rewards:
                        step_rewards.append(blue_round_rewards[predator_id])
                    else:
                        step_rewards.append(-250)
                # for predator_id in red_actions:
                #     if predator_id in red_round_rewards:
                #         step_rewards.append(red_round_rewards[predator_id])
                #     else:
                #         step_rewards.append(-500)

        font = pygame.font.Font(None, cell_size*10)

        if self.party_result == -1:
            for predator_id in blue_actions:
                if predator_id in blue_round_rewards:
                    step_rewards.append(blue_round_rewards[predator_id])
                else:
                    step_rewards.append(-250)
            # for predator_id in blue_actions:
            #     if predator_id in blue_round_rewards:
            #         step_rewards.append(blue_round_rewards[predator_id] + 2500*(len(self.player_blue.predators) - len(self.player_red.predators)))
            #     else:
            #         step_rewards.append(-500 + 2500*(len(self.player_blue.predators) - len(self.player_red.predators)))
            # for predator_id in red_actions:
            #     if predator_id in red_round_rewards:
            #         step_rewards.append(red_round_rewards[predator_id] + 2500*(len(self.player_red.predators) - len(self.player_blue.predators)))
            #     else:
            #         step_rewards.append(-500 + 2500*(len(self.player_red.predators) - len(self.player_blue.predators)))
            text = font.render('Undecided', True, (0,0,255))
            text_rect = text.get_rect()
            text_rect.center = (350, 350)
            screen.blit(text, text_rect)
            pygame.display.update()
            self.player_blue.score += 1
            self.player_red.score += 1
            time.sleep(5)

        elif self.party_result == 1:
            for predator_id in blue_actions:
                if predator_id in blue_round_rewards:
                    step_rewards.append(blue_round_rewards[predator_id] + 5000)
                else:
                    step_rewards.append(-250)
            # for predator_id in red_actions:
            #     if predator_id in red_round_rewards:
            #         step_rewards.append(red_round_rewards[predator_id] - 2500*len(self.player_blue.predators)/len(red_actions))
            #     else:
            #         step_rewards.append(-2500*len(self.player_blue.predators)/len(red_actions))
            text = font.render(self.player_blue.player_id + ' (Blue) Won', True, (0,0,255))
            text_rect = text.get_rect()
            text_rect.center = (350, 350)
            screen.blit(text, text_rect)
            pygame.display.update()
            self.player_blue.score += 2
            time.sleep(5)

        elif self.party_result == 0:
            for predator_id in blue_actions:
                if predator_id in blue_round_rewards:
                    step_rewards.append(blue_round_rewards[predator_id] - 5000*len(self.player_red.predators)/len(blue_actions))
                else:
                    step_rewards.append(-250 - 5000*len(self.player_red.predators)/len(blue_actions))
            # for predator_id in red_actions:
            #     if predator_id in red_round_rewards:
            #         step_rewards.append(red_round_rewards[predator_id] + 5000)
            #     else:
            #         step_rewards.append(-500)
            text = font.render(self.player_red.player_id + ' (Red) Won', True, (255,0,0))
            text_rect = text.get_rect()
            text_rect.center = (350, 350)
            screen.blit(text, text_rect)
            pygame.display.update()
            self.player_red.score += 2
            time.sleep(5)

        else:
            print('You closed the Simulation before it ended')

        self.player_blue.reset()
        self.player_red.reset()

        pygame.quit()

        return step_rewards, step_log_probas, step_state_values

def train(pid, shared_model, args):

    torch.manual_seed(args.seed+pid)
    # Create environment with a random seed
    # env = gym.make(args.env_name)
    # env.seed(args.seed+pid)
    state_space = 245
    action_space = 5

    # Initialize a local copy of actor-critic shared_model.
    local_model = ActorCritic(state_space, action_space)

    # Instantiate optimization algorithm.
    optimizer = torch.optim.SGD(shared_model.parameters(), lr=args.learning_rate, momentum=args.momentum)

    episode = 0
    episode_rewards = []
    episode_policy_loss = []
    episode_value_loss = []
    while True:

        # Load the model parameters from global copy.
        local_model.load_state_dict(shared_model.state_dict())

        if args.verbose:
            log_parameter_metrics("local", local_model)
            log_parameter_metrics("shared", shared_model)

        # Fetch current state
        # state = env.reset()
        # state = torch.as_tensor(state, dtype=torch.float64)
        # done = False

        # Run episode
        # step = 1
        step_rewards = []
        step_log_probas = []
        step_state_values = []

        blue_behaviour = model_behaviour(local_model)
        red_behaviour = random_behaviour()
        # red_behaviour = model_behaviour(local_model)
        player_blue = player('Sana', blue_behaviour)
        player_red = player('Nabin', red_behaviour)
        game = party(player_blue, player_red, local_model, args)
        step_rewards, step_log_probas, step_state_values = game.start()


        # Calculate loss over the trajectory
        R = 0.0
        policy_loss = 0.0
        value_loss = 0.0
        for idx in reversed(range(len(step_rewards))):
            R = args.gamma * R + step_rewards[idx]
            advantage = R - step_state_values[idx]
            value_loss = value_loss + advantage.pow(2)
            policy_loss = policy_loss - step_log_probas[idx]*advantage

        # Reset gradient
        optimizer.zero_grad()

        # Calculate gradients by combining actor and critic loss.
        # This is happening on the local_model.
        loss = policy_loss + 0.5 * value_loss
        loss.backward()

        episode_rewards.append(sum(step_rewards[:-1]))
        episode_policy_loss.append(policy_loss)
        episode_value_loss.append(value_loss)

        # Clip gradients.
        torch.nn.utils.clip_grad_norm_(local_model.parameters(), 50)

        # Copy the gradients on local_model to the shared_model.
        for local_param, global_param in zip(local_model.parameters(),
                                             shared_model.parameters()):
            global_param.grad = local_param.grad

        # Backprop the gradients.
        optimizer.step()

        # Log metrics.
        if episode % 1 == 0:
            episode_rewards_ = episode_rewards[-100:]
            episode_policy_loss = episode_policy_loss[-100:]
            episode_value_loss = episode_value_loss[-100:]
            avg_reward = sum(episode_rewards_)/len(episode_rewards_)
            avg_policy_loss = sum(episode_policy_loss)/len(episode_policy_loss)
            avg_value_loss = sum(episode_value_loss)/len(episode_value_loss)
            print(f"Episode: {episode}")
            print(f"{pid} - Average Reward: {avg_reward}")
            print(f"{pid} - Loss: {avg_policy_loss} {avg_value_loss}")

        episode += 1
        # Save metrics on completion.
        if (episode > args.max_episode):
            plt.figure()
            plt.title("Average reward")
            plt.plot(range(0, episode), episode_rewards)
            plt.xlabel("episode")
            plt.ylabel("Average Reward per 100 episode")
            plt.savefig(args.model_path+"/1.png")
            break

    return 0


if __name__ == '__main__':
    # args = args()
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # Set the method to start a subprocess.
    # Using `spawn` here because it handles error propagation across multiple
    # sub-processes. When any of the subprocess fails it raises exception on
    # join.
    mp.set_start_method('spawn')

    # Initialize actor-critic model here. The parameters initialized here
    # will be shared across all the sub-processes for both policy and value
    # network.
    # env = gym.make(args.env_name)
    # state_space = env.observation_space.shape[0]
    # action_space = env.action_space.n
    model = ActorCritic(245, 5)
    model.share_memory()

    processes = []
    for pid in range(args.num_processes):

        # Start process
        p = mp.Process(target=train, args=(pid, model, args, ))
        p.start()
        processes.append(p)

    # Wait for all processes to complete
    for p in processes:
        p.join()

    torch.save(model.state_dict(), args.model_path+f"/{1}")