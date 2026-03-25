import pygame
import random
import numpy as np

# Colors
WHITE = (255, 255, 255)
RED = (200, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
BLACK = (0, 0, 0)

# Game Settings
BLOCK_SIZE = 20
SPEED = 40

class SnakeGame:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height

        # Init pygame
        pygame.init()
        self.display = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption('Snake AI')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('arial', 25)
        self.reset()

    def reset(self):
        # Starting position
        self.direction = 'RIGHT'
        self.head = [self.width//2, self.height//2]
        self.snake = [
            self.head[:],
            [self.head[0]-BLOCK_SIZE, self.head[1]],
            [self.head[0]-2*BLOCK_SIZE, self.head[1]]
        ]
        self.score = 0
        self.food = None
        self.place_food()
        self.frame_iteration = 0

    def place_food(self):
        x = random.randint(0, (self.width-BLOCK_SIZE)//BLOCK_SIZE)*BLOCK_SIZE
        y = random.randint(0, (self.height-BLOCK_SIZE)//BLOCK_SIZE)*BLOCK_SIZE
        self.food = [x, y]
        if self.food in self.snake:
            self.place_food()

    def step(self, action):
        self.frame_iteration += 1

        # Quit event
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # Move snake
        self.move(action)
        self.snake.insert(0, self.head[:])

        # Check game over
        reward = 0
        game_over = False

        if self.is_collision() or self.frame_iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # Check food
        if self.head == self.food:
            self.score += 1
            reward = 10
            self.place_food()
        else:
            self.snake.pop()

        # Update display
        self.update_ui()
        self.clock.tick(SPEED)

        return reward, game_over, self.score

    def is_collision(self, point=None):
        if point is None:
            point = self.head
        # Hit wall
        if point[0] >= self.width or point[0] < 0:
            return True
        if point[1] >= self.height or point[1] < 0:
            return True
        # Hit itself
        if point in self.snake[1:]:
            return True
        return False

    def move(self, action):
        # Actions: [straight, right, left]
        directions = ['RIGHT', 'DOWN', 'LEFT', 'UP']
        idx = directions.index(self.direction)

        if action == 0:   # Straight
            new_dir = directions[idx]
        elif action == 1: # Turn right
            new_dir = directions[(idx+1) % 4]
        else:             # Turn left
            new_dir = directions[(idx-1) % 4]

        self.direction = new_dir

        if self.direction == 'RIGHT':
            self.head[0] += BLOCK_SIZE
        elif self.direction == 'LEFT':
            self.head[0] -= BLOCK_SIZE
        elif self.direction == 'DOWN':
            self.head[1] += BLOCK_SIZE
        elif self.direction == 'UP':
            self.head[1] -= BLOCK_SIZE

    def update_ui(self):
        self.display.fill(BLACK)

        # Draw snake
        for part in self.snake:
            pygame.draw.rect(self.display, GREEN,
                           pygame.Rect(part[0], part[1],
                                      BLOCK_SIZE, BLOCK_SIZE))

        # Draw food
        pygame.draw.rect(self.display, RED,
                        pygame.Rect(self.food[0], self.food[1],
                                   BLOCK_SIZE, BLOCK_SIZE))

        # Draw score
        text = self.font.render(f'Score: {self.score}', True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()

    def get_state(self):
        head = self.snake[0]

        # Points around head
        point_l = [head[0]-BLOCK_SIZE, head[1]]
        point_r = [head[0]+BLOCK_SIZE, head[1]]
        point_u = [head[0], head[1]-BLOCK_SIZE]
        point_d = [head[0], head[1]+BLOCK_SIZE]

        # Current direction
        dir_r = self.direction == 'RIGHT'
        dir_l = self.direction == 'LEFT'
        dir_u = self.direction == 'UP'
        dir_d = self.direction == 'DOWN'

        state = [
            # Danger straight
            (dir_r and self.is_collision(point_r)) or
            (dir_l and self.is_collision(point_l)) or
            (dir_u and self.is_collision(point_u)) or
            (dir_d and self.is_collision(point_d)),

            # Danger right
            (dir_u and self.is_collision(point_r)) or
            (dir_d and self.is_collision(point_l)) or
            (dir_l and self.is_collision(point_u)) or
            (dir_r and self.is_collision(point_d)),

            # Danger left
            (dir_d and self.is_collision(point_r)) or
            (dir_u and self.is_collision(point_l)) or
            (dir_r and self.is_collision(point_u)) or
            (dir_l and self.is_collision(point_d)),

            # Direction
            dir_r, dir_l, dir_u, dir_d,

            # Food location
            self.food[0] < head[0],  # Food left
            self.food[0] > head[0],  # Food right
            self.food[1] < head[1],  # Food up
            self.food[1] > head[1],  # Food down
        ]

        return np.array(state, dtype=int)