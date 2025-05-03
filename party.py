from world import *

import argparse
import torch
import torch.multiprocessing as mp
import random
import time
import pygame
from a3c import ActorCritic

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
            self.player_blue.update_predator_list()
            self.player_red.update_predator_list()
            self.world.update_world_grid()
            self.show_world(pygame, screen, background_color, line_color, window_size, cell_size, num_rows, num_cols, font)
            # time.sleep(0.2)

            self.party_result = self.world.check_party_state()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

        font = pygame.font.Font(None, cell_size*10)

        if self.party_result == -1:
            text = font.render('Undecided', True, (0,0,255))
            text_rect = text.get_rect()
            text_rect.center = (350, 350)
            screen.blit(text, text_rect)
            pygame.display.update()
            self.player_blue.score += 1
            self.player_red.score += 1
            time.sleep(5)

        elif self.party_result == 1:
            text = font.render(self.player_blue.player_id + ' (Blue) Won', True, (0,0,255))
            text_rect = text.get_rect()
            text_rect.center = (350, 350)
            screen.blit(text, text_rect)
            pygame.display.update()
            self.player_blue.score += 2
            time.sleep(5)

        elif self.party_result == 0:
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

        return 0