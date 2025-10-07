# 🏒 FrozenLake 5x5 Reinforcement Learning Suite

A comprehensive implementation of the FrozenLake environment with multiple reinforcement learning algorithms and beautiful animated visualizations.

## 📋 Overview

This project provides a complete reinforcement learning environment and agent collection for the 5x5 FrozenLake problem. It includes both model-based (Dynamic Programming) and model-free (Q-Learning) approaches with stunning matplotlib animations that visualize the learning process.

### 🎯 Environment Description
- **Grid Size**: 5x5
- **Start Position**: (0,0) - Top left corner
- **Goal Position**: (4,4) - Bottom right corner  
- **Actions**: 4 directional movements (LEFT, DOWN, RIGHT, UP)
- **Rewards**: +1.0 for reaching the goal, 0.0 otherwise
- **Terminal States**: Goal position only
- **Environment Type**: Deterministic (no slipping)

## 🤖 Agents Collection

### 📁 Core Files
- **`frozenlake_env.py`** - Main environment implementation following Gymnasium API
- **`random_agent.py`** - Random agent with enhanced visualization (baseline)
- **`value_iteration_agent.py`** - Value Iteration algorithm with convergence animation
- **`policy_iteration_agent.py`** - Policy Iteration algorithm with detailed step tracking
- **`q_learning_agent.py`** - Q-Learning agent with training progress visualization

## 🎯 Algorithm Comparison

| Algorithm | Type | Learning | Convergence | Performance |
|-----------|------|----------|-------------|-------------|
| **Random** | Baseline | None | N/A | ~0% success |
| **Value Iteration** | Model-Based | Instant | 9 iterations | 100% success |
| **Policy Iteration** | Model-Based | Instant | 9 iterations | 100% success |
| **Q-Learning** | Model-Free | 1000 episodes | Gradual | 100% success |

## 🚀 How to Run

### Prerequisites
```bash
pip install numpy matplotlib
```

### 1. Random Agent (Baseline)
```bash
python random_agent.py
```
**Features:**
- Random action selection
- Beautiful dual-panel visualization
- Action distribution statistics
- Episode path tracking
- Success/failure indicators

### 2. Value Iteration Agent ⭐
```bash
python value_iteration_agent.py
```
**Features:**
- Dynamic Programming algorithm
- Convergence animation showing value function evolution
- Policy visualization with arrows
- Optimal policy execution
- 9-iteration convergence

### 3. Policy Iteration Agent ⭐
```bash
python policy_iteration_agent.py
```
**Features:**
- Policy evaluation + improvement cycles
- 4-panel animation showing detailed learning process
- Policy change tracking
- Value function evolution
- Random-to-optimal policy transformation

### 4. Q-Learning Agent ⭐⭐
```bash
python q_learning_agent.py
```
**Features:**
- Model-free reinforcement learning
- 1000-episode training with ε-greedy exploration
- Real-time learning curve visualization
- Q-value evolution animation
- 100% success rate achievement

### 5. Environment Testing
```bash
python frozenlake_env.py
```
Basic environment testing with simple visualization.

## 🎮 Gymnasium Philosophy Usage

The environment follows the standard Gymnasium API:

```python
from frozenlake_env import make_frozen_lake

# Create environment (like gym.make())
env = make_frozen_lake()

# Reset environment  
state, info = env.reset()

# Run episode
terminated = False
truncated = False

while not (terminated or truncated):
    action = env.action_space.sample()  # Random action
    state, reward, terminated, truncated, info = env.step(action)
    
# Clean up
env.close()
```

## 🎨 Visualization Features

### 🎬 Animation Types

#### Random Agent (`random_agent.py`)
- **Left Panel**: Real-time grid with agent position and action arrows
- **Right Panel**: Live action distribution statistics
- **Color Coding**: 
  - 🟢 START (light green)
  - 🔵 FROZEN (light blue) 
  - 🟡 GOAL (gold)
  - 🟣 AGENT (purple circle)

#### Value Iteration (`value_iteration_agent.py`)
- **Training Animation**: 2-panel convergence visualization
  - Value function heatmap evolution
  - Policy arrow development
- **Execution**: Optimal policy demonstration
- **Value Display**: Numerical values in grid cells

#### Policy Iteration (`policy_iteration_agent.py`)  
- **Training Animation**: 4-panel detailed process
  - Value function evolution
  - Policy arrow changes
  - Value change differences
  - Policy change highlighting
- **Evaluation Steps**: Shows iterative policy evaluation
- **Improvement Tracking**: Highlights policy modifications

#### Q-Learning (`q_learning_agent.py`)
- **Training Animation**: 4-panel learning progress
  - Value function from Q-values
  - Policy evolution from exploration to exploitation
  - Q-value visualization for best actions
  - Real-time learning curve with moving averages
- **Episode Execution**: Q-value bar charts for action selection
- **Performance Metrics**: Success rate, steps, rewards over time

## ⚙️ Configuration

### Speed Control
All agents support delay parameter adjustment:
```python
# Fast visualization
agent.run_episode(max_steps=100, delay=0.1)

# Medium speed (recommended)  
agent.run_episode(max_steps=100, delay=0.5)

# Slow for educational purposes
agent.run_episode(max_steps=100, delay=1.0)
```

### Q-Learning Parameters
Customize learning behavior in `q_learning_agent.py`:
```python
agent = QLearningAgent(
    alpha=0.5,          # Learning rate
    gamma=0.9,          # Discount factor
    epsilon=0.9,        # Initial exploration rate
    epsilon_decay=0.995, # Exploration decay
    epsilon_min=0.01    # Minimum exploration
)
```

### Training Episodes
Adjust training length:
```python
agent.train(num_episodes=1000, animate_every=50)  # Store animation every 50 episodes
```

## 🎯 Key Features

### 🔬 Algorithm Implementation
✅ **Complete RL Suite** - Random, Value Iteration, Policy Iteration, Q-Learning  
✅ **Model-Based vs Model-Free** - Compare different learning approaches  
✅ **Convergence Analysis** - Visualize how algorithms reach optimal solutions  
✅ **Performance Comparison** - See efficiency differences between methods  

### 🎨 Visualization Excellence  
✅ **Animated Learning** - Watch algorithms learn in real-time  
✅ **Multi-Panel Displays** - Comprehensive information visualization  
✅ **Professional Rendering** - Publication-quality matplotlib graphics  
✅ **Interactive Experience** - User-controlled episode execution  

### 🛠️ Technical Quality
✅ **Gymnasium Compatible** - Modern RL environment standards  
✅ **Clean Code Structure** - Well-documented, modular design  
✅ **Educational Focus** - Perfect for learning RL concepts  
✅ **Resource Management** - Proper cleanup and memory handling  

## 🔧 Customization

### Grid Layout
Modify the environment description in `FrozenLakeEnv.__init__()`:
```python
self.desc = np.array([
    list("SFFFF"),  # S = Start
    list("FFFFF"),  # F = Frozen (safe)
    list("FFFFF"),  # H = Hole (add holes as needed)
    list("FFFFF"),  # G = Goal  
    list("FFFFG")
])
```

### Action Space
The environment supports 4 discrete actions:
- `0` - LEFT ←
- `1` - DOWN ↓  
- `2` - RIGHT →
- `3` - UP ↑

## 🎓 Learning Objectives

### 📚 Reinforcement Learning Concepts
- **Dynamic Programming** - Value and Policy Iteration algorithms
- **Temporal Difference Learning** - Q-Learning with experience replay
- **Exploration vs Exploitation** - ε-greedy policy implementation
- **Convergence Analysis** - Understanding algorithm behavior
- **Policy Evaluation** - How agents learn optimal behaviors

### 💻 Technical Skills
- **Gymnasium API** - Modern RL environment interface
- **Algorithm Implementation** - From pseudocode to working code
- **Visualization Techniques** - Advanced matplotlib animations
- **Performance Analysis** - Comparing algorithm efficiency
- **Code Organization** - Professional Python development practices

### 🧠 Theoretical Understanding
- **Model-Based vs Model-Free** - When to use each approach
- **Bellman Equations** - Foundation of dynamic programming
- **Q-Functions** - Action-value function learning
- **Policy Spaces** - Understanding optimal policies
- **Convergence Guarantees** - Why algorithms work

## 🐛 Troubleshooting

### Common Issues
1. **Import Errors**: Make sure numpy and matplotlib are installed
2. **Animation Window Issues**: Run from command line for best experience
3. **Slow Performance**: Adjust delay parameters or reduce episode count
4. **Memory Issues**: Close matplotlib windows between runs
5. **Q-Learning Not Learning**: Increase exploration (epsilon) or training episodes

### Performance Tips
- **Fast Training**: Use `delay=0.1` and `num_episodes=500`
- **Educational Speed**: Use `delay=1.0` for step-by-step observation
- **Production**: Use `animate_every=100` for less frequent animation updates
- **Debugging**: Print Q-values or policies using built-in methods

### Algorithm-Specific Notes
- **Value Iteration**: Should converge in ~9 iterations
- **Policy Iteration**: May take more iterations but finds exact optimum
- **Q-Learning**: Needs sufficient exploration; 100% success achievable

## 🏆 Expected Results

### Optimal Policy (All Algorithms)
The learned policy should resemble:
```
| ↓ | ↓ | ↓ | ↓ | ↓ |
| ↓ | ↓ | ↓ | ↓ | ↓ |
| ↓ | ↓ | ↓ | ↓ | ↓ |
| ↓ | ↓ | ↓ | ↓ | ↓ |
| → | → | → | → | G |
```

### Performance Metrics
- **Success Rate**: 100% (optimal algorithms)
- **Average Steps**: 8 steps (optimal path length)
- **Convergence**: Value/Policy Iteration in <10 iterations
- **Q-Learning**: 100% success rate after 1000 episodes

## 📚 Further Reading

- [Sutton & Barto: Reinforcement Learning](http://incompleteideas.net/book/the-book.html)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Dynamic Programming in RL](https://web.stanford.edu/class/cme241/lecture_slides/dynamic_programming.pdf)
- [Q-Learning Original Paper](https://link.springer.com/content/pdf/10.1007/BF00992698.pdf)

## 🏅 Project Highlights

🎖️ **Complete RL Implementation** - Four different algorithmic approaches  
🎖️ **Educational Excellence** - Perfect for RL course demonstrations  
🎖️ **Publication Quality** - Professional visualizations and clean code  
🎖️ **Practical Learning** - Hands-on experience with core RL algorithms  

---

**🚀 Happy Learning and Exploring Reinforcement Learning! 🤖**