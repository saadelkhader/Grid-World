from q_learning_agent_move_goal import QLearningMoveGoalAgent

def main():
    agent = QLearningMoveGoalAgent()
    agent.load_q(r'c:\\Users\\User\\Downloads\\TP1\\saved_q_move_goal_300.npy')
    agent.save_training_animation(r'c:\\Users\\User\\Downloads\\TP1\\training_anim_move_goal.gif', episodes=2, max_steps=200, fps=5, greedy=True, move_goal_each_episode=True)

if __name__ == '__main__':
    main()
