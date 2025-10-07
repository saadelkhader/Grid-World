from q_learning_nn_agent import QLearningNNAgent
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--snap-every', type=int, default=5)
    parser.add_argument('--out', default='saved_q_nn.gif')
    parser.add_argument('--fps', type=int, default=2)
    parser.add_argument('--load-model', default=None)
    parser.add_argument('--save-model', default='saved_q_nn.npz')
    args = parser.parse_args()

    agent = QLearningNNAgent()
    if args.load_model and os.path.exists(args.load_model):
        agent.load_model(args.load_model)

    snaps = []
    total = args.episodes
    step = args.snap_every
    i = 0
    while i < total:
        to_run = min(step, total - i)
        agent.train(num_episodes=to_run, move_goal_each_episode=True, verbose=False)
        snaps.append(agent.export_q_table())
        i += to_run

    # optionally save final model
    if args.save_model:
        agent.save_model(args.save_model)

    # ensure absolute path for output
    out = args.out
    if not os.path.isabs(out):
        out = os.path.join(os.getcwd(), out)

    agent.save_q_gif(out, snaps, fps=args.fps)


if __name__ == '__main__':
    main()
