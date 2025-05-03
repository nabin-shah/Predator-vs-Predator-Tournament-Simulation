# Predator vs. Predator — Reinforcement Learning Tournament
A competitive multi-agent simulation using reinforcement learning to train predator agents in a dynamic environment.

#  Overview
This project simulates a Predator vs. Predator tournament where two teams of agents compete in a circular arena. Each predator has energy, health, and attack capabilities, and learns strategies for survival and dominance using the A3C (Asynchronous Advantage Actor-Critic) algorithm.

# Features
100 × 100 unit circular arena
Two teams of 50 predators each (Red Team & Blue Team)
Health and energy-based survival mechanics
Attack, reproduction, and eating behaviors
Reinforcement learning with actor-critic architecture
PyTorch implementation with GPU acceleration (CUDA)

# Algorithms & Tools
A3C (Asynchronous Advantage Actor-Critic)
Python 3
PyTorch
CUDA (optional for GPU training)

# Project Structure
├── main.py         # Runs the simulation / tournament
├── train.py        # Trains the agents
├── models.py       # Neural network models
├── environment.py  # Defines the game environment
├── utils.py        # Helper functions
└── requirements.txt # Project dependencies

# Prerequisites
Python 3.x
PyTorch
CUDA-enabled GPU (optional, for faster training)