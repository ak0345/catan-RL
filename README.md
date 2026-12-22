# Mini-Catan — Multi-Agent RL Environment & DQN Framework

<p>
  <img src="https://img.shields.io/badge/KCL_BSc_Dissertation-First--Class_Honours-2563eb?style=flat-square&labelColor=0b0f14" alt="KCL BSc Dissertation"/>
  <img src="https://img.shields.io/badge/PyTorch-1e293b?style=flat-square&logo=pytorch&logoColor=f97316&labelColor=0b0f14" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Multi--Agent_RL-6--Head_DQN-1e293b?style=flat-square&labelColor=0b0f14" alt="Multi-Agent RL"/>
  <img src="https://img.shields.io/badge/Environment-OpenAI_Gym-1e293b?style=flat-square&labelColor=0b0f14" alt="OpenAI Gym"/>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/catan-rl-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/catan-rl-light.svg">
  <img alt="Mini-Catan Multi-Agent RL environment and DQN study" src="assets/catan-rl-dark.svg" width="100%">
</picture>

<br/>

This repository contains a configurable implementation of a simplified Settlers of Catan board game (**Mini-Catan**) built from scratch in Python and PyTorch for evaluating and training reinforcement learning agents. Developed as a First-Class Honours BSc Computer Science with AI dissertation at King's College London, it provides a complete hexagonal game engine, an OpenAI Gym interface, an interactive GUI, evaluation analysis scripts, and multiple baseline and DQN agent implementations.

---

## Key Findings (BSc Dissertation)

- **Strong policy learning vs. random play:** Multi-head self-play DQN agents (6 decision heads decomposing placement, construction, and trading choices) achieve an **88.9% win rate against random baselines** on the configurable hexagonal board.
- **Resource-accumulation vs. victory-conversion gap:** Against the strategic `GreedyAgent` heuristic, model-free DQN policies learn coherent resource acquisition and economic activity yet fail to reliably convert accumulated resources into terminal victory points.
- **Research motivation:** This conversion gap—where myopic value estimation struggles to plan multi-turn build sequences and anticipate opponent tempo—directly motivates follow-on research on **JAX-accelerated multi-agent simulation** and **learned world models** for long-horizon strategic planning and emergent exchange in MARL.

---

## Overview

Mini-Catan implements core Catan mechanics including:

- Configurable hexagonal board with stochastic resource production
- Settlement and road construction with connectivity and placement rules
- Resource trading between players and with the bank
- Longest road achievement
- Victory point scoring and termination conditions

The framework is designed for training and evaluating AI approaches in a resource-constrained, partially observable, multi-agent setting.

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/ak0345/catan-RL.git
cd catan-RL
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### Playing Games

Run games with human players, AI agents, or combinations using `play_game.py`:

```bash
python play_game.py experiment_name [options]
```

Options:

- `-m {human_vs_agent,agent_vs_human,human_vs_human,agent_vs_agent}`: Game mode
- `-a1 AGENT1`: Agent for player 1 (e.g., `"RandomAgent"`, `"DQNAgent"`)
- `-a1dqn AGENT1_DQN_MODEL`: Path to DQN model for agent 1 (if applicable)
- `-a2 AGENT2`: Agent for player 2
- `-a2dqn AGENT2_DQN_MODEL`: Path to DQN model for agent 2 (if applicable)
- `-n NUM_GAMES`: Number of games to simulate (for `agent_vs_agent` mode)
- `-r`: Render the game visually

Example:

```bash
python play_game.py experiment1 -m agent_vs_agent -a1 DQNAgent -a1dqn models/best_model.pt -a2 GreedyAgent -n 100
```

### Training Agents

Train DQN agents with configurable self-play schedules using `train_dqnagent.py`:

```bash
python train_dqnagent.py [options]
```

Key options:

- `--episodes EPISODES`: Number of training episodes
- `--save-interval SAVE_INTERVAL`: How often to save model checkpoints
- `--eval-interval EVAL_INTERVAL`: How often to evaluate the agent
- `--self-play-start SELF_PLAY_START`: Episode to start incorporating self-play
- `--load-model LOAD_MODEL`: Path to pre-trained model for continued training
- `--eval-only`: Only evaluate a pre-trained model

Example:

```bash
python train_dqnagent.py --episodes 5000 --save-interval 100 --self-play-start 2000 --agent-name dqn_agent1
```

### Human vs. AI Play

For a human vs. AI game, use:

```bash
python play_game.py experiment_name -m human_vs_agent -a2 GreedyAgent -r
```

This opens an interactive console where you can input game commands. Type `game.render()` to see the board state and `game.step(action)` to take actions.

---

## Agent Types

The repository includes four agent implementations:

1. **`RandomAgent`**: Makes uniformly random legal moves
2. **`RandomAgentV2`**: Uses weighted probabilities for action selection
3. **`GreedyAgent`**: Implements heuristic reward functions for strategic gameplay
4. **`DQNAgent`**: Multi-head deep Q-network (6 decision heads) trained via self-play

---

## Project Structure

```text
catan-RL/
├── mini_catan/          # Core game engine and OpenAI Gym environment
│   ├── Board.py         # Hexagonal board state and construction rules
│   ├── Hex.py           # Hexagonal tile implementation
│   ├── Player.py        # Player inventories, scoring, and trading logic
│   ├── enums.py         # Game constants and enumeration types
│   └── CatanEnv.py      # OpenAI Gym environment wrapper
├── catan_agent/         # Agent implementations
│   ├── RandomAgent.py   # Uniform random legal-move baseline
│   ├── RandomAgentV2.py # Weighted random baseline
│   ├── GreedyAgent.py   # Strategic heuristic opponent
│   └── DQNAgent.py      # 6-head Deep Q-Network agent
├── analysis/            # Evaluation and plotting scripts for dissertation experiments
├── utils/               # Shared helper utilities
├── gui.py               # Visual board renderer / interactive GUI
├── gui_assets/          # Sprites and graphical assets used by gui.py
├── play_game.py         # CLI entrypoint for human and agent matches
├── train_dqnagent.py    # CLI entrypoint for DQN self-play training and evaluation
├── DQN_Data_chi/        # Logged training/evaluation outputs (chi run configuration)
├── DQN_Data_phi/        # Logged training/evaluation outputs (phi run configuration)
├── DQN_Data_psi/        # Logged training/evaluation outputs (psi run configuration)
└── requirements.txt     # Python dependencies
```

---

## Creating Custom Agents

Create custom agents by implementing the agent interface:

1. Create a new file `catan_agent/YourAgentName.py`
2. Implement a class with the same name as the file
3. Include an `__init__(self, player_index)` method
4. Implement an `act(self, obs, board, game)` method that returns valid actions
5. Use your agent with `-a1 YourAgentName` or `-a2 YourAgentName`

---

## License

This project is provided for academic and research purposes.
