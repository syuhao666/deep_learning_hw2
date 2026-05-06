import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm
import sys

# --- 1. 字體設定 ---
def get_supported_font():
    possible_fonts = []
    if sys.platform == "win32":
        possible_fonts = ["SimHei", "Microsoft JhengHei"]
    elif sys.platform == "darwin":
        possible_fonts = ["PingFang TC", "Hiragino Sans"]
    else:
        possible_fonts = ["Noto Sans TC", "WenQuanYi Micro Hei"]

    for font_name in possible_fonts:
        if fm.findfont(fm.FontProperties(family=font_name)):
            return fm.FontProperties(family=font_name)
    return fm.FontProperties()

FONT_PROP = get_supported_font()

# --- 2. 懸崖步行環境定義 ---
class CliffWalkingEnv:
    def __init__(self, rows=4, cols=12):
        self.rows = rows
        self.cols = cols
        self.start_state = (rows - 1, 0)
        self.goal_state = (rows - 1, cols - 1)
        self.cliff = [(rows - 1, c) for c in range(1, cols - 1)]
        self.action_space = [0, 1, 2, 3] # 上, 下, 左, 右
        self.action_vectors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def reset(self):
        self.current_state = self.start_state
        return self.current_state

    def step(self, state, action):
        row, col = state
        dr, dc = self.action_vectors[action]
        next_row = max(0, min(self.rows - 1, row + dr))
        next_col = max(0, min(self.cols - 1, col + dc))
        next_state = (next_row, next_col)

        done = False
        reward = -1

        if next_state in self.cliff:
            reward = -100
            next_state = self.start_state
        elif next_state == self.goal_state:
            reward = -1
            done = True

        return next_state, reward, done

    def is_cliff(self, state): return state in self.cliff
    def is_goal(self, state): return state == self.goal_state
    def is_start(self, state): return state == self.start_state

# --- 3. 代理人 (Agents) ---
class BaseAgent:
    def __init__(self, env, alpha=0.1, gamma=1.0, epsilon=0.1):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((env.rows, env.cols, len(env.action_space)))

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.env.action_space)
        else:
            return np.argmax(self.q_table[state])

    def update(self, s, a, r, s_next, a_next): raise NotImplementedError

class QLearningAgent(BaseAgent):
    def update(self, s, a, r, s_next, a_next):
        max_q_next = np.max(self.q_table[s_next])
        self.q_table[s][a] += self.alpha * (r + self.gamma * max_q_next - self.q_table[s][a])

class SarsaAgent(BaseAgent):
    def update(self, s, a, r, s_next, a_next):
        q_next = self.q_table[s_next][a_next]
        self.q_table[s][a] += self.alpha * (r + self.gamma * q_next - self.q_table[s][a])

# --- 4. 訓練函數 ---
def train(agent, env, num_episodes=500):
    rewards_history = []
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        action = agent.choose_action(state) if isinstance(agent, SarsaAgent) else agent.choose_action(state)

        while True:
            if isinstance(agent, QLearningAgent):
                action = agent.choose_action(state)
                next_state, reward, done = env.step(state, action)
                next_action = agent.choose_action(next_state)
                agent.update(state, action, reward, next_state, next_action)
            elif isinstance(agent, SarsaAgent):
                next_state, reward, done = env.step(state, action)
                next_action = agent.choose_action(next_state)
                agent.update(state, action, reward, next_state, next_action)
                action = next_action
            
            episode_reward += reward
            state = next_state
            if done: break
            
        rewards_history.append(episode_reward)
    return rewards_history

# --- 5. 繪製策略圖 (Policy) ---
def plot_policy(agent, env, title):
    fig, ax = plt.subplots(figsize=(10, 3))
    rows, cols = env.rows, env.cols
    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))
    ax.grid(color='black', linestyle='-', linewidth=1)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.invert_yaxis()

    action_to_arrow = {0: (0, -0.35), 1: (0, 0.35), 2: (-0.35, 0), 3: (0.35, 0)}

    for r in range(rows):
        for c in range(cols):
            if env.is_cliff((r, c)) or env.is_goal((r, c)): continue
            best_action = np.argmax(agent.q_table[r, c])
            arrow_pos = action_to_arrow[best_action]
            arrow = patches.FancyArrow(c, r, arrow_pos[0], arrow_pos[1], width=0.03, head_width=0.12, head_length=0.15, fc='k', ec='k', zorder=2)
            ax.add_patch(arrow)

    ax.text(0, 3, '起點', fontproperties=FONT_PROP, ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(11, 3, '終點', fontproperties=FONT_PROP, ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(5.5, 3, '懸崖', fontproperties=FONT_PROP, ha='center', va='center', fontsize=12, fontweight='bold')

    path = []
    state = env.start_state
    done = False
    while not done:
        path.append(state)
        action = np.argmax(agent.q_table[state])
        next_state, _, done = env.step(state, action)
        if next_state in path: break
        state = next_state

    if done:
        path.append(env.goal_state)
        path_y, path_x = zip(*path)
        ax.plot(path_x, path_y, linestyle='--', color='dodgerblue', linewidth=2.5, dash_capstyle='round', zorder=3)

    ax.set_title(title, fontproperties=FONT_PROP, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

# --- 6. 進行多次實驗並繪製比較圖 (Reward Curve) ---
def run_experiments(runs=50, episodes=500, alpha=0.5, epsilon=0.1):
    env = CliffWalkingEnv()
    
    sarsa_rewards_all = np.zeros(episodes)
    q_rewards_all = np.zeros(episodes)

    print(f"開始執行 {runs} 次實驗以獲取平均表現...")
    for i in range(runs):
        # 初始化新的代理人
        sarsa_agent = SarsaAgent(env, alpha=alpha, epsilon=epsilon)
        q_agent = QLearningAgent(env, alpha=alpha, epsilon=epsilon)
        
        # 訓練並累加 Rewards
        sarsa_rewards_all += np.array(train(sarsa_agent, env, num_episodes=episodes))
        q_rewards_all += np.array(train(q_agent, env, num_episodes=episodes))
        
        # 顯示進度
        print(f"\r進度: {i+1}/{runs}", end="")
        
    print("\n實驗完成！")
    
    # 計算平均值
    sarsa_avg = sarsa_rewards_all / runs
    q_avg = q_rewards_all / runs
    return sarsa_avg, q_avg

def plot_reward_comparison(sarsa_avg, q_avg, episodes=500):
    # 為了讓曲線如圖片般平滑，這裡使用移動平均(Moving Average)
    window_size = 10
    sarsa_smooth = np.convolve(sarsa_avg, np.ones(window_size)/window_size, mode='valid')
    q_smooth = np.convolve(q_avg, np.ones(window_size)/window_size, mode='valid')
    
    plt.figure(figsize=(8, 6))
    
    # 繪製曲線 (顏色設定為接近您提供的圖片)
    plt.plot(sarsa_smooth, label='Sarsa', color='lightseagreen', linewidth=2)
    plt.plot(q_smooth, label='Q-learning', color='tab:red', linewidth=2)
    
    # 圖表細節設定
    plt.ylim(-100, 0)
    plt.xlim(0, episodes)
    plt.xlabel('Episodes', fontsize=12)
    plt.ylabel('Reward Sum for Episode', fontsize=12)
    plt.title('Sarsa Vs. Q-Learning Cliff Walking\nEpsilon=0.1, Alpha=0.5\n(averaged over 50 runs)', fontsize=14)
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# --- 主程式執行 ---
if __name__ == "__main__":
    # 1. 訓練單一 Agent 以繪製策略圖 (使用較低學習率以確保策略收斂清晰)
    env = CliffWalkingEnv()
    ql_agent_single = QLearningAgent(env, alpha=0.1, epsilon=0.1)
    sarsa_agent_single = SarsaAgent(env, alpha=0.1, epsilon=0.1)
    train(ql_agent_single, env, num_episodes=500)
    train(sarsa_agent_single, env, num_episodes=500)
    
    plot_policy(ql_agent_single, env, "Q-learning 策略")
    plot_policy(sarsa_agent_single, env, "Sarsa 策略")
    
    # 2. 執行 50 次實驗繪製學習效能比較圖 (使用圖表要求的參數: Alpha=0.5)
    RUNS = 50
    EPISODES = 500
    ALPHA = 0.5
    EPSILON = 0.1
    
    sarsa_avg_rewards, q_avg_rewards = run_experiments(runs=RUNS, episodes=EPISODES, alpha=ALPHA, epsilon=EPSILON)
    plot_reward_comparison(sarsa_avg_rewards, q_avg_rewards, episodes=EPISODES)