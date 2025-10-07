import numpy as np
import os
import sys
import matplotlib
# Use non-interactive backend by default
if '--render' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from frozenlake_env import make_frozen_lake
try:
    from PIL import Image
except Exception:
    Image = None


def relu(x):
    return np.maximum(0, x)


def relu_deriv(x):
    return (x > 0).astype(float)


class QLearningNNAgent:
    """Simple Q-learning with a small NumPy MLP function approximator.

    This implementation uses a one-hidden-layer MLP and online SGD updates
    (no replay buffer) so it has no external dependencies beyond NumPy.
    It represents states as one-hot vectors of size nrow*ncol.
    """

    def __init__(self, env=None, hidden_size=64, lr=0.01, gamma=0.99,
                 epsilon=0.9, epsilon_decay=0.995, epsilon_min=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.env = env if env is not None else make_frozen_lake()
        self.nrow = self.env.nrow
        self.ncol = self.env.ncol
        self.n_states = self.nrow * self.ncol
        self.n_actions = 4

        self.hidden_size = hidden_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Initialize weights (small Gaussian)
        self.W1 = np.random.randn(self.hidden_size, self.n_states) * 0.01
        self.b1 = np.zeros((self.hidden_size,))
        self.W2 = np.random.randn(self.n_actions, self.hidden_size) * 0.01
        self.b2 = np.zeros((self.n_actions,))

        # training stats
        self.episode_rewards = []
        self.episode_steps = []

    def state_to_input(self, state):
        # state may be tuple (r,c) or integer
        if isinstance(state, tuple):
            idx = state[0] * self.ncol + state[1]
        else:
            idx = int(state)
        x = np.zeros((self.n_states,), dtype=float)
        x[idx] = 1.0
        return x

    def forward(self, x):
        z1 = self.W1.dot(x) + self.b1
        a1 = relu(z1)
        z2 = self.W2.dot(a1) + self.b2
        return z1, a1, z2

    def predict(self, state):
        x = self.state_to_input(state)
        _, _, q = self.forward(x)
        return q

    def choose_action(self, state, training=True):
        if training and np.random.rand() < self.epsilon:
            return np.random.choice(self.env.action_space)
        q = self.predict(state)
        return int(np.argmax(q))

    def update(self, state, action, reward, next_state, done):
        # forward pass
        x = self.state_to_input(state)
        z1, a1, q = self.forward(x)
        q_sa = q[action]

        # compute TD target
        if done:
            target = reward
        else:
            q_next = self.predict(next_state)
            target = reward + self.gamma * np.max(q_next)

        # compute gradient of (q_sa - target)^2
        td_error = q_sa - target  # derivative factor

        # grad w.r.t. output layer
        dq = np.zeros_like(q)
        dq[action] = 2.0 * td_error

        dW2 = np.outer(dq, a1)  # shape (n_actions, hidden)
        db2 = dq.copy()

        da1 = self.W2.T.dot(dq)  # shape (hidden,)
        dz1 = da1 * relu_deriv(z1)

        dW1 = np.outer(dz1, x)
        db1 = dz1.copy()

        # SGD update (note negative gradient step)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, num_episodes=1000, max_steps=200, verbose=True, move_goal_each_episode=True):
        """Train the NN agent.

        New optional behavior:
        - record_q_every (int): if >0, captures the Q-table every N episodes and returns the list of snapshots.
        - gif export handled by caller using save_q_gif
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
                self.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                steps += 1

            # decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

            self.episode_rewards.append(total_reward)
            self.episode_steps.append(steps)

            if verbose and (ep + 1) % max(1, num_episodes // 10) == 0:
                recent_avg = np.mean(self.episode_rewards[-min(100, len(self.episode_rewards)):])
                print(f"Episode {ep+1}/{num_episodes} | Avg reward (recent): {recent_avg:.3f} | Epsilon: {self.epsilon:.3f}")

        return self

    def save_q_gif(self, path, q_snapshots, fps=5, cmap='viridis'):
        """Save a GIF visualizing a series of Q-table snapshots.

        Each snapshot is a numpy array shape (nrow, ncol, n_actions). We render the
        max-Q heatmap and overlay arrows for greedy actions.
        """
        if Image is None:
            raise RuntimeError('Pillow required to save GIFs. Install with: pip install pillow')

        frames = []
        for Q in q_snapshots:
            fig, ax = plt.subplots(figsize=(4, 4))
            # max-Q heatmap
            maxq = np.max(Q, axis=2)
            im = ax.imshow(maxq, cmap=cmap, interpolation='nearest', origin='upper')
            ax.set_title('Max-Q heatmap')
            ax.set_xticks(range(self.ncol))
            ax.set_yticks(range(self.nrow))
            # overlay greedy arrows
            policy = np.argmax(Q, axis=2)
            for i in range(self.nrow):
                for j in range(self.ncol):
                    a = int(policy[i, j])
                    dx = 0.0
                    dy = 0.0
                    if a == 0:
                        dx = -0.3
                    elif a == 1:
                        dy = 0.3
                    elif a == 2:
                        dx = 0.3
                    elif a == 3:
                        dy = -0.3
                    ax.arrow(j, i, dx, dy, head_width=0.2, head_length=0.1, fc='w', ec='w')

            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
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

        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        duration = int(1000 / max(1, fps))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)
        print(f"Saved Q GIF to {path}")

    # Persistence
    def save_model(self, path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
        print(f"Saved model to {path}")

    def load_model(self, path):
        data = np.load(path)
        self.W1 = data['W1']
        self.b1 = data['b1']
        self.W2 = data['W2']
        self.b2 = data['b2']
        print(f"Loaded model from {path}")

    def export_q_table(self):
        # produce a dense Q-table by querying NN for every state
        Q = np.zeros((self.nrow, self.ncol, self.n_actions))
        for r in range(self.nrow):
            for c in range(self.ncol):
                q = self.predict((r, c))
                Q[r, c] = q
        return Q


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--out-model', default='saved_q_nn.npz')
    parser.add_argument('--no-move-goal', action='store_true')
    args = parser.parse_args()

    agent = QLearningNNAgent(hidden_size=args.hidden, lr=args.lr)
    agent.train(num_episodes=args.episodes, move_goal_each_episode=not args.no_move_goal)
    agent.save_model(args.out_model)
