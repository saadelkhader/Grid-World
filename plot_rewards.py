import argparse
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # use non-interactive backend so script works in headless environments
import matplotlib.pyplot as plt


def plot_rewards(episode_rewards, window=50, out_path='training_rewards.png'):
    episodes = np.arange(1, len(episode_rewards) + 1)
    rewards = np.array(episode_rewards)

    # moving average (simple)
    if window is None or window <= 1:
        movavg = rewards
        mov_x = episodes
    else:
        movavg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        mov_x = np.arange(window, len(rewards) + 1)

    cumsum = np.cumsum(rewards)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(episodes, rewards, color='lightgray', marker='.', linestyle='-', alpha=0.6, label='Episode reward')
    ax1.plot(mov_x, movavg, color='tab:blue', linewidth=2, label=f'{window}-episode moving average')
    ax1.set_ylabel('Reward per episode')
    ax1.legend(loc='upper left')
    ax1.grid(alpha=0.3)

    ax2.plot(episodes, cumsum, color='tab:green', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Cumulative reward')
    ax2.grid(alpha=0.3)

    fig.suptitle('Training Rewards Evolution')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out_path)
    print(f"Saved reward plot to {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train an agent and plot reward evolution')
    parser.add_argument('--agent', choices=['q', 'q_shaping'], default='q', help='Which Q-learning agent to use')
    parser.add_argument('--episodes', type=int, default=500, help='Number of training episodes')
    parser.add_argument('--window', type=int, default=50, help='Moving average window')
    parser.add_argument('--out', default='training_rewards.png', help='Output image filename')
    parser.add_argument('--no-move-goal', action='store_true', help='Do not move goal each episode (default: move)')
    args = parser.parse_args()

    try:
        if args.agent == 'q':
            from q_learning_agent import QLearningAgent
        else:
            from q_learning_avec_shaping import QLearningAgent
    except Exception as e:
        print('Error importing agent classes:', e)
        raise

    agent = QLearningAgent()

    move_goal_flag = not args.no_move_goal

    print(f"Training agent ({args.agent}) for {args.episodes} episodes... move_goal_each_episode={move_goal_flag}")
    try:
        agent.train(num_episodes=args.episodes, animate_every=args.episodes + 1, verbose=True, move_goal_each_episode=move_goal_flag)
    except Exception as e:
        print('Error during training:', e)
        raise

    if not hasattr(agent, 'episode_rewards'):
        print('No episode_rewards found on agent')
    else:
        # create output directory if needed
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        plot_rewards(agent.episode_rewards, window=args.window, out_path=args.out)
