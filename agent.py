import torch
import random
import numpy as np
from collections import deque
from game import SnakeGame
from model import LinearQNet, QTrainer

# Settings
MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001
GAMMA = 0.9

class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0  # Randomness
        self.gamma = GAMMA
        self.memory = deque(maxlen=MAX_MEMORY)

        # Neural Network
        self.model = LinearQNet(11, 256, 3)
        self.trainer = QTrainer(
            self.model,
            lr=LR,
            gamma=self.gamma
        )

    def remember(self, state, action, reward, next_state, done):
        # Store experience in memory
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        # Train on batch of experiences
        if len(self.memory) > BATCH_SIZE:
            sample = random.sample(self.memory, BATCH_SIZE)
        else:
            sample = list(self.memory)

        states, actions, rewards, next_states, dones = zip(*sample)
        self.trainer.train_step(
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def train_short_memory(self, state, action, reward, next_state, done):
        # Train on single experience
        self.trainer.train_step(
            state, action, reward, next_state, done
        )

    def get_action(self, state):
        # Random moves at start
        # Gets smarter over time
        self.epsilon = 80 - self.n_games
        final_move = [0, 0, 0]

        if random.randint(0, 200) < self.epsilon:
            # Random move (Exploration)
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            # AI move (Exploitation)
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move
