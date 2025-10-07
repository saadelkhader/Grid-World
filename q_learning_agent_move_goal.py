import numpy as np
import sys
import matplotlib
# Use non-interactive backend by default so scripts can run headless.
# If user requests `--render` on the command line, we avoid forcing 'Agg'
# so a GUI backend (e.g., TkAgg) can open a window on the user's machine.
if '--render' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
try:
    from PIL import Image
except Exception:
    Image = None
from frozenlake_env import make_frozen_lake


class QLearningMoveGoalAgent:
    """Q-Learning agent that (optionally) moves the goal each episode.

    By default this agent will request the environment to randomize the goal(s)
    on each call to reset() during training.
    """

    def __init__(self, env=None, alpha=0.1, gamma=0.9, epsilon=0.9, epsilon_decay=0.995, epsilon_min=0.01):
        self.env = env if env is not None else make_frozen_lake()
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.action_mapping = {0: 'LEFT', 1: 'DOWN', 2: 'RIGHT', 3: 'UP'}

        # Q-table indexed by [row, col, action]
        self.Q = np.zeros((self.env.nrow, self.env.ncol, 4))

        # training history
        self.episode_rewards = []
        self.episode_steps = []

    def state_to_coords(self, state):
        if isinstance(state, tuple):
            return state
        return (state // self.env.ncol, state % self.env.ncol)

    def choose_action(self, state, training=True):
        row, col = self.state_to_coords(state)
        if training and np.random.random() < self.epsilon:
            return np.random.choice(self.env.action_space)
        return int(np.argmax(self.Q[row, col]))

    def update_q_value(self, state, action, reward, next_state, done):
        row, col = self.state_to_coords(state)
        next_row, next_col = self.state_to_coords(next_state)

        current_q = self.Q[row, col, action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_row, next_col])
        self.Q[row, col, action] += self.alpha * (target - current_q)

    def get_policy_from_q(self):
        policy = np.zeros((self.env.nrow, self.env.ncol), dtype=int)
        for i in range(self.env.nrow):
            for j in range(self.env.ncol):
                if (i, j) not in self.env.terminal_states:
                    policy[i, j] = int(np.argmax(self.Q[i, j]))
        return policy

    def train(self, num_episodes=1000, max_steps=200, verbose=True, move_goal_each_episode=True, render=False):
        """Train the agent.

        move_goal_each_episode (bool): if True, call env.reset(options={'move_goal': True}) each episode.
        """
        self.episode_rewards = []
        self.episode_steps = []

        for ep in range(num_episodes):
            if move_goal_each_episode:
                state, _ = self.env.reset(options={'move_goal': True})
            else:
                state, _ = self.env.reset()

            total_reward = 0.0
            steps = 0
            done = False

            while not done and steps < max_steps:
                action = self.choose_action(state, training=True)
                next_state, reward, terminated, truncated, _ = self.env.step(int(action))
                done = terminated or truncated
                self.update_q_value(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                steps += 1
                # Optionally render the environment during training. This will open
                # a GUI window only if a GUI-capable matplotlib backend is active
                # (pass --render on the CLI to enable). Surround with try/except to
                # avoid breaking training if rendering is unsupported.
                if render:
                    try:
                        self.env.render()
                    except Exception:
                        # Ignore rendering errors during training
                        pass

            # decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

            self.episode_rewards.append(total_reward)
            self.episode_steps.append(steps)

            if verbose and (ep + 1) % max(1, num_episodes // 10) == 0:
                recent_avg = np.mean(self.episode_rewards[-min(100, len(self.episode_rewards)):])
                print(f"Episode {ep+1}/{num_episodes} | Avg reward (recent): {recent_avg:.3f} | Epsilon: {self.epsilon:.3f}")

        return self.Q

    # Persistence helpers
    def save_q(self, path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        np.save(path, self.Q)
        print(f"Saved Q to {path}")

    def load_q(self, path):
        data = np.load(path)
        if data.shape != self.Q.shape:
            raise ValueError('Shapes do not match')
        self.Q = data
        print(f"Loaded Q from {path}")

    def save_episode_rewards(self, path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        np.save(path, np.array(self.episode_rewards))
        print(f"Saved episode rewards to {path}")

    def save_reward_plot(self, path, window=50):
        if len(self.episode_rewards) == 0:
            raise RuntimeError('No rewards to plot')
        episodes = np.arange(1, len(self.episode_rewards) + 1)
        rewards = np.array(self.episode_rewards)
        if window is None or window <= 1:
            movavg = rewards
            mov_x = episodes
        else:
            movavg = np.convolve(rewards, np.ones(window) / window, mode='valid')
            mov_x = np.arange(window, len(rewards) + 1)
        cumsum = np.cumsum(rewards)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        ax1.plot(episodes, rewards, color='lightgray', marker='.', linestyle='-', alpha=0.6, label='Episode reward')
        # Only plot moving average if it has data and x matches length
        if movavg.size > 0 and mov_x.size == movavg.size:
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
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        print(f"Saved reward plot to {path}")

    def save_training_animation(self, path, episodes=1, max_steps=200, fps=5, greedy=True, move_goal_each_episode=False):
        """Run the agent for `episodes` episodes and save a GIF showing the agent steps.

        - greedy: if True, use greedy policy (argmax Q) during recording
        - move_goal_each_episode: if True, call env.reset(options={'move_goal': True}) before each recorded episode
        """
        if Image is None:
            raise RuntimeError('Pillow (PIL) is required to save GIFs. Please install it: pip install pillow')

        frames = []
        original_epsilon = self.epsilon
        try:
            # For recording we prefer deterministic greedy behavior
            if greedy:
                self.epsilon = 0.0

            for ep in range(episodes):
                if move_goal_each_episode:
                    state, _ = self.env.reset(options={'move_goal': True})
                else:
                    state, _ = self.env.reset()

                fig, ax = plt.subplots(figsize=(6, 6))
                step = 0
                done = False
                current_action = None
                # capture initial frame
                self.env.render_game_state(ax, state, step, current_action, self.action_mapping)
                fig.canvas.draw()
                w, h = fig.canvas.get_width_height()
                buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
                try:
                    buf = buf.reshape((h, w, 4))
                except Exception:
                    # fallback if ordering is different
                    buf = buf.reshape((w, h, 4)).transpose((1, 0, 2))
                rgb = buf[:, :, :3]
                frames.append(Image.fromarray(rgb))

                while not done and step < max_steps:
                    if greedy:
                        row, col = self.state_to_coords(state)
                        action = int(np.argmax(self.Q[row, col]))
                    else:
                        action = self.choose_action(state, training=False)

                    next_state, reward, terminated, truncated, _ = self.env.step(int(action))
                    done = terminated or truncated
                    step += 1
                    current_action = action
                    state = next_state

                    ax.clear()
                    self.env.render_game_state(ax, state, step, current_action, self.action_mapping)
                    fig.canvas.draw()
                    w, h = fig.canvas.get_width_height()
                    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
                    try:
                        buf = buf.reshape((h, w, 4))
                    except Exception:
                        buf = buf.reshape((w, h, 4)).transpose((1, 0, 2))
                    rgb = buf[:, :, :3]
                    frames.append(Image.fromarray(rgb))

                plt.close(fig)

            # save as GIF
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            duration = int(1000 / max(1, fps))
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)
            print(f"Saved training animation to {path}")
        finally:
            # restore epsilon
            self.epsilon = original_epsilon


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--out-q', default='saved_q_move_goal.npy')
    parser.add_argument('--out-plot', default='training_rewards_move_goal.png')
    parser.add_argument('--no-move-goal', action='store_true', help='Do not move goal each episode')
    parser.add_argument('--render', action='store_true', help='Show environment window during training (requires GUI backend)')
    parser.add_argument('--make-gif', action='store_true', help='Create a GIF of the agent after training')
    parser.add_argument('--gif-path', default='training_anim_move_goal.gif', help='Path to save the GIF')
    parser.add_argument('--gif-episodes', type=int, default=2, help='Number of episodes to record for the GIF')
    parser.add_argument('--gif-fps', type=int, default=5, help='Frames per second for the GIF')
    parser.add_argument('--gif-max-steps', type=int, default=200, help='Max steps per recorded episode')
    args = parser.parse_args()

    agent = QLearningMoveGoalAgent()
    agent.train(num_episodes=args.episodes, move_goal_each_episode=not args.no_move_goal, render=args.render)
    agent.save_q(args.out_q)
    agent.save_episode_rewards('episode_rewards_move_goal.npy')
    agent.save_reward_plot(args.out_plot, window=50)
    if args.make_gif:
        try:
            agent.save_training_animation(args.gif_path, episodes=args.gif_episodes, max_steps=args.gif_max_steps, fps=args.gif_fps, greedy=True, move_goal_each_episode=not args.no_move_goal)
        except Exception as e:
            print(f"Failed to create GIF: {e}")
