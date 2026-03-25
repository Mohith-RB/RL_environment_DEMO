import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agent import Agent
from game import SnakeGame
import numpy as np

# Track scores
plot_scores = []
plot_mean_scores = []
total_score = 0
record = 0

def plot(scores, mean_scores):
    plt.figure(figsize=(10, 5))
    plt.title('Snake AI Training Progress')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score per Game')
    plt.plot(mean_scores, label='Average Score')
    plt.legend()
    plt.savefig('training_progress.png')
    plt.close()
    print('Progress chart saved! ✅')

def train():
    global total_score, record

    agent = Agent()
    game = SnakeGame()

    print('🐍 Snake AI Training Started!')
    print('='*40)

    while True:
        # Get current state
        state = game.get_state()

        # Get AI action
        action = agent.get_action(state)

        # Perform action
        reward, done, score = game.step(
            action.index(1)
        )

        # Get new state
        new_state = game.get_state()

        # Train short memory
        agent.train_short_memory(
            state,
            action,
            reward,
            new_state,
            done
        )

        # Remember experience
        agent.remember(
            state,
            action,
            reward,
            new_state,
            done
        )

        if done:
            # Game over - train long memory
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            # New record!
            if score > record:
                record = score
                agent.model.save()
                print(f'🏆 New Record! Game: {agent.n_games} Score: {score}')

            # Track progress
            total_score += score
            mean_score = total_score / agent.n_games
            plot_scores.append(score)
            plot_mean_scores.append(mean_score)

            print(
                f'Game: {agent.n_games} | '
                f'Score: {score} | '
                f'Record: {record} | '
                f'Average: {mean_score:.2f}'
            )

            # Save progress chart every 10 games
            if agent.n_games % 10 == 0:
                plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    train()