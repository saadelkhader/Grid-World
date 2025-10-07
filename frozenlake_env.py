import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Tuple, Dict, Any, Iterable, List


class FrozenLakeEnv:
    """
    Flexible FrozenLake environment.

    Parameters
    - size: (nrow, ncol)
    - desc: optional explicit grid (2D array-like of characters 'S','F','H','G')
    - start: optional start coordinate (r,c)
    - goal / goals / goal_count: specify goal positions or random count
    - holes / hole_count: specify hole positions or random count
    - goal_color: matplotlib color for goal cells
    - agent_color: matplotlib color for agent

    The environment is deterministic: actions move the agent in the four cardinal directions
    and stay inside the grid. Cells marked 'H' or 'G' are terminal.
    """

    def __init__(
        self,
        size: Tuple[int, int] = (5, 5),
        desc: np.ndarray | None = None,
        start: Tuple[int, int] | None = None,
        goal: Tuple[int, int] | None = None,
        goals: Iterable[Tuple[int, int]] | None = None,
    goal_count: int | None = None,
    holes: Iterable[Tuple[int, int]] | None = None,
    hole_count: int | None = None,
    goal_color: str = "red",
        agent_color: str = "green",
        seed: int | None = None,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.nrow, self.ncol = size
        if self.nrow <= 0 or self.ncol <= 0:
            raise ValueError("size must be positive integers")

        self.num_states = self.nrow * self.ncol
        self.num_actions = 4  # LEFT, DOWN, RIGHT, UP
        self.action_space = [0, 1, 2, 3]

        # Build base desc
        if desc is not None:
            desc = np.asarray(desc)
            if desc.shape != (self.nrow, self.ncol):
                raise ValueError("Provided desc shape does not match size")
            self.desc = desc.astype("<U1").copy()
        else:
            self.desc = np.full((self.nrow, self.ncol), "F", dtype="<U1")

        # Start position
        self.start_state = start if start is not None else (0, 0)
        sr, sc = self.start_state
        if not (0 <= sr < self.nrow and 0 <= sc < self.ncol):
            raise ValueError("start position out of bounds")

        # Place holes
        hole_positions: List[Tuple[int, int]] = []
        if holes is not None:
            hole_positions = [tuple(h) for h in holes]
        elif hole_count is not None and hole_count > 0 and desc is None:
            free = [(i, j) for i in range(self.nrow) for j in range(self.ncol) if (i, j) != self.start_state]
            if hole_count >= len(free):
                hole_positions = free
            else:
                chosen = np.random.choice(len(free), size=hole_count, replace=False)
                hole_positions = [free[i] for i in chosen]

        for (hr, hc) in hole_positions:
            if 0 <= hr < self.nrow and 0 <= hc < self.ncol and (hr, hc) != self.start_state:
                self.desc[hr, hc] = "H"

        # Place start cell marker
        self.desc[sr, sc] = "S"

        # Determine goal positions
        goal_positions: List[Tuple[int, int]] = []
        if goals is not None:
            goal_positions = [tuple(g) for g in goals]
        elif goal is not None:
            goal_positions = [tuple(goal)]
        elif goal_count is not None and goal_count > 0 and desc is None:
            free = [(i, j) for i in range(self.nrow) for j in range(self.ncol) if self.desc[i, j] == "F" and (i, j) != self.start_state]
            if goal_count >= len(free):
                goal_positions = free
            else:
                chosen = np.random.choice(len(free), size=goal_count, replace=False)
                goal_positions = [free[i] for i in chosen]
        else:
            goal_positions = [(self.nrow - 1, self.ncol - 1)]

        # Place goals
        for (gr, gc) in goal_positions:
            if 0 <= gr < self.nrow and 0 <= gc < self.ncol:
                self.desc[gr, gc] = "G"

        # Colors
        self.goal_color = goal_color
        self.agent_color = agent_color

        # Terminal states: all H and G
        self.terminal_states = [(i, j) for i in range(self.nrow) for j in range(self.ncol) if self.desc[i, j] in ("H", "G")]

        # Keep goal list
        self.goal_positions = goal_positions
        self.goal_state = goal_positions[0] if len(goal_positions) > 0 else (self.nrow - 1, self.ncol - 1)

        # Current state
        self.state = self.start_state
        self.last_action = None
        self.observation_space = (self.nrow, self.ncol)

    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[Tuple[int, int], Dict[str, Any]]:
        if seed is not None:
            np.random.seed(seed)

        # options can request moving the goal(s) dynamically per reset
        if options is None:
            options = {}

        if options.get('goal') is not None or options.get('goals') is not None or options.get('goal_count') is not None or options.get('move_goal'):
            g = options.get('goal')
            gs = options.get('goals')
            gc = options.get('goal_count')
            if options.get('move_goal') and g is None and gs is None and gc is None:
                gc = len(self.goal_positions) if getattr(self, 'goal_positions', None) else 1
            self.set_goals(goals=gs or ([tuple(g)] if g is not None else None), goal_count=gc)

        self.state = self.start_state
        self.last_action = None
        return self.state, {}

    def set_goals(self, goals: Iterable[Tuple[int, int]] | None = None, goal_count: int | None = None):
        """Set or randomize goal positions.

        If `goals` is provided, places those goals. Otherwise if `goal_count` provided,
        randomly selects that many free 'F' cells (excluding the start) and sets them as goals.
        This updates `self.desc`, `self.goal_positions`, `self.goal_state` and `self.terminal_states`.
        """
        # Clear existing goals
        for (i, j) in [(r, c) for r in range(self.nrow) for c in range(self.ncol) if self.desc[r, c] == 'G']:
            self.desc[i, j] = 'F'

        goal_positions: List[Tuple[int, int]] = []
        if goals is not None:
            goal_positions = [tuple(g) for g in goals]
        elif goal_count is not None and goal_count > 0:
            free = [(i, j) for i in range(self.nrow) for j in range(self.ncol) if self.desc[i, j] == 'F' and (i, j) != self.start_state]
            if goal_count >= len(free):
                goal_positions = free
            else:
                chosen = np.random.choice(len(free), size=goal_count, replace=False)
                goal_positions = [free[i] for i in chosen]
        else:
            goal_positions = [(self.nrow - 1, self.ncol - 1)]

        for (gr, gc) in goal_positions:
            if 0 <= gr < self.nrow and 0 <= gc < self.ncol:
                self.desc[gr, gc] = 'G'

        # Terminal states: all H and G
        self.terminal_states = [(i, j) for i in range(self.nrow) for j in range(self.ncol) if self.desc[i, j] in ('H', 'G')]

        # Keep goal list
        self.goal_positions = goal_positions
        self.goal_state = goal_positions[0] if len(goal_positions) > 0 else (self.nrow - 1, self.ncol - 1)

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, bool, Dict[str, Any]]:
        assert action in self.action_space, "Invalid action."
        row, col = self.state
        self.last_action = action

        if action == 0:  # LEFT
            col = max(col - 1, 0)
        elif action == 1:  # DOWN
            row = min(row + 1, self.nrow - 1)
        elif action == 2:  # RIGHT
            col = min(col + 1, self.ncol - 1)
        elif action == 3:  # UP
            row = max(row - 1, 0)

        next_state = (row, col)
        self.state = next_state
        terminated = next_state in self.terminal_states
        truncated = False
        reward = 0.0
        if self.desc[next_state[0], next_state[1]] == "G":
            reward = 1.0

        return next_state, reward, terminated, truncated, {}

    def render(self, mode: str = "matplotlib"):
        if mode == "text":
            desc = self.desc.copy()
            r, c = self.state
            desc[r, c] = "A"
            print("\n".join(["".join(row) for row in desc]))
        else:
            self._render_matplotlib()

    def _render_matplotlib(self, fig=None, ax=None):
        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
            new_fig = True
        else:
            new_fig = False
            ax.clear()

        # grid lines
        for i in range(self.nrow + 1):
            ax.axhline(y=i, color="black", linewidth=1)
        for j in range(self.ncol + 1):
            ax.axvline(x=j, color="black", linewidth=1)

        # draw cells
        for i in range(self.nrow):
            for j in range(self.ncol):
                cell = self.desc[i, j]
                if cell == "S":
                    color = "lightgreen"
                    text = "START"
                    text_color = "darkgreen"
                elif cell == "F":
                    color = "lightblue"
                    text = ""
                    text_color = "black"
                elif cell == "H":
                    color = "red"
                    text = "HOLE"
                    text_color = "white"
                elif cell == "G":
                    color = self.goal_color
                    text = "GOAL"
                    text_color = "darkred"
                else:
                    color = "white"
                    text = ""
                    text_color = "black"

                rect = patches.Rectangle((j, self.nrow - i - 1), 1, 1, facecolor=color, edgecolor="black", linewidth=1, alpha=0.8)
                ax.add_patch(rect)
                if text:
                    ax.text(j + 0.5, self.nrow - i - 0.5, text, ha="center", va="center", fontsize=10, fontweight="bold", color=text_color)

        # draw agent
        ar, ac = self.state
        agent_circle = patches.Circle((ac + 0.5, self.nrow - ar - 0.5), 0.3, color=self.agent_color, alpha=0.9, zorder=10)
        ax.add_patch(agent_circle)
        ax.text(ac + 0.5, self.nrow - ar - 0.5, "AGENT", ha="center", va="center", fontsize=8, fontweight="bold", color="white")

        ax.set_xlim(0, self.ncol)
        ax.set_ylim(0, self.nrow)
        ax.set_aspect("equal")
        ax.set_xticks(range(self.ncol + 1))
        ax.set_yticks(range(self.nrow + 1))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title(f"FrozenLake {self.nrow}x{self.ncol} - Agent at {self.state}")

        if new_fig:
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.1)

        return fig, ax

    def render_game_state(self, ax, state, step_count, current_action, action_mapping):
        # similar to _render_matplotlib but draw an arrow for action
        # create grid
        for i in range(self.nrow + 1):
            ax.axhline(y=i, color="black", linewidth=1)
        for j in range(self.ncol + 1):
            ax.axvline(x=j, color="black", linewidth=1)

        # draw cells
        for i in range(self.nrow):
            for j in range(self.ncol):
                cell = self.desc[i, j]
                if cell == "S":
                    color = "lightgreen"
                    text = "START"
                    text_color = "darkgreen"
                elif cell == "F":
                    color = "lightblue"
                    text = ""
                    text_color = "black"
                elif cell == "H":
                    color = "red"
                    text = "HOLE"
                    text_color = "white"
                elif cell == "G":
                    color = self.goal_color
                    text = "GOAL"
                    text_color = "darkred"
                else:
                    color = "white"
                    text = ""
                    text_color = "black"

                rect = patches.Rectangle((j, self.nrow - i - 1), 1, 1, facecolor=color, edgecolor="black", linewidth=1, alpha=0.8)
                ax.add_patch(rect)
                if text:
                    ax.text(j + 0.5, self.nrow - i - 0.5, text, ha="center", va="center", fontsize=10, fontweight="bold", color=text_color)

        # draw agent
        ar, ac = state
        agent_circle = patches.Circle((ac + 0.5, self.nrow - ar - 0.5), 0.25, color=self.agent_color, alpha=0.95, zorder=10)
        ax.add_patch(agent_circle)
        ax.text(ac + 0.5, self.nrow - ar - 0.5, "AGENT", ha="center", va="center", fontsize=8, fontweight="bold", color="white")

        # draw action arrow if available
        if step_count > 0 and current_action is not None:
            arrow_props = dict(arrowstyle="->", color="red", lw=3, alpha=0.9)
            if current_action == 0:  # LEFT
                ax.annotate("", xy=(ac + 0.2, self.nrow - ar - 0.5), xytext=(ac + 0.8, self.nrow - ar - 0.5), arrowprops=arrow_props)
            elif current_action == 1:  # DOWN
                ax.annotate("", xy=(ac + 0.5, self.nrow - ar - 0.8), xytext=(ac + 0.5, self.nrow - ar - 0.2), arrowprops=arrow_props)
            elif current_action == 2:  # RIGHT
                ax.annotate("", xy=(ac + 0.8, self.nrow - ar - 0.5), xytext=(ac + 0.2, self.nrow - ar - 0.5), arrowprops=arrow_props)
            elif current_action == 3:  # UP
                ax.annotate("", xy=(ac + 0.5, self.nrow - ar - 0.2), xytext=(ac + 0.5, self.nrow - ar - 0.8), arrowprops=arrow_props)

        ax.set_xlim(0, self.ncol)
        ax.set_ylim(0, self.nrow)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        action_name = action_mapping[current_action] if (current_action is not None and current_action in action_mapping) else str(current_action)
        ax.set_title(f"Current State: {state}\nNext Action: {action_name}")

    def seed(self, seed: int | None = None):
        if seed is None:
            return
        np.random.seed(seed)

    def close(self):
        plt.close("all")


def make_frozen_lake(
    size: Tuple[int, int] = (5, 5),
    desc: np.ndarray | None = None,
    start: Tuple[int, int] | None = None,
    goal: Tuple[int, int] | None = None,
    goals: Iterable[Tuple[int, int]] | None = None,
    goal_count: int | None = None,
    holes: Iterable[Tuple[int, int]] | None = None,
    hole_count: int | None = None,
        goal_color: str = "red",
    agent_color: str = "green",
    seed: int | None = None,
):
    return FrozenLakeEnv(size=size, desc=desc, start=start, goal=goal, goals=goals, goal_count=goal_count, holes=holes, hole_count=hole_count, goal_color=goal_color, agent_color=agent_color, seed=seed)
