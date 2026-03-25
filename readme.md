# 🐍 Snake AI — Reinforcement Learning with PyTorch

<div align="center">

![Snake AI Banner](https://img.shields.io/badge/Snake_AI-Reinforcement_Learning-brightgreen?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch)
![Python](https://img.shields.io/badge/Python-3.11.7-3776AB?style=for-the-badge&logo=python)
![Pygame](https://img.shields.io/badge/Pygame-Game_Engine-00B140?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**An AI that teaches itself to play Snake from scratch using Deep Q-Learning and PyTorch**

[🎮 Demo](#demo) • [🚀 Quick Start](#quick-start) • [🧠 How It Works](#how-it-works) • [📊 Results](#results) • [🤗 Hugging Face](#hugging-face)

</div>

---

## 🎯 What is This Project?

This project builds a **self-learning Snake AI** using **Reinforcement Learning (RL)**. The AI starts with zero knowledge and teaches itself to play Snake by playing thousands of games, learning from every mistake and reward.

> **No human teaches it. No rules are hardcoded. It learns everything by itself.**

---

## 🌍 The RL Environment

The Snake game acts as the **RL Environment** — the world where our AI lives and learns.

```
+---------------------------+
|                           |
|   🐍 ➡️                   |
|                           |
|           🍎              |
|                           |
+---------------------------+
      ↑ YOUR ENVIRONMENT
```

| Component | Role |
|-----------|------|
| 🌍 **Environment** | The Snake Game World (`game.py`) |
| 🤖 **Agent** | The AI Player (`agent.py`) |
| 🧠 **Brain** | PyTorch Neural Network (`model.py`) |
| 🎓 **Teacher** | Training Loop (`train.py`) |

---

## 🧠 How It Works

### The Learning Cycle

```
👀 SEE          🤔 DECIDE        🎯 REWARD        📚 LEARN
─────────────────────────────────────────────────────────
AI looks   →   Move Up/     →   +10 Ate Food  →  Remember
at game        Down/Left/       -10 Hit Wall      & Improve
state          Right             0  Survived
```

### Neural Network Architecture

```
INPUT LAYER          HIDDEN LAYERS         OUTPUT LAYER
(11 neurons)    →   (256 → 256 neurons)  →  (3 neurons)

11 Game Sensors:                            3 Decisions:
• Danger ahead                              • Go Straight
• Danger right                              • Turn Right  
• Danger left                               • Turn Left
• Direction (4)
• Food location (4)
```

### Reward System

| Action | Reward |
|--------|--------|
| 🍎 Ate food | `+10` |
| 💀 Hit wall | `-10` |
| 💀 Hit itself | `-10` |
| ➡️ Survived | `0` |

---

## 📁 Project Structure

```
snake_ai/
│
├── 🎮 game.py          # RL Environment — Snake Game World
├── 🧠 model.py         # PyTorch Neural Network — AI Brain  
├── 🤖 agent.py         # AI Agent — Decision Maker
├── 🎓 train.py         # Training Loop — The Teacher
│
├── 📊 training_progress.png   # Auto-generated progress chart
├── 📋 README.md               # You are here!
│
└── model/
    └── 💾 model.pth           # Saved AI Brain (best model)
```

---

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.11.7
```

### Installation

```bash
# Clone the repository
git clone https://github.com/Mohith-RB/snake_ai.git
cd snake_ai

# Install required libraries
pip install torch torchvision pygame numpy matplotlib huggingface_hub
```

### Run Training

```bash
python train.py
```

### What You Will See

```
🐍 Snake AI Training Started!
========================================
Game: 1   | Score: 0  | Record: 0  | Average: 0.00
Game: 10  | Score: 2  | Record: 4  | Average: 1.20
Game: 50  | Score: 8  | Record: 12 | Average: 5.40
🏆 New Record! Game: 100 Score: 25
Game: 100 | Score: 25 | Record: 25 | Average: 12.30
```

---

## 📊 Results

### AI Improvement Over Time

| Games Played | Average Score | AI Behavior |
|-------------|---------------|-------------|
| 1 - 20 | 0 - 2 | 😅 Random moves, dies quickly |
| 20 - 50 | 2 - 5 | 🤔 Starts avoiding walls |
| 50 - 100 | 5 - 15 | 😊 Chases food actively |
| 100 - 200 | 15 - 30 | 🔥 Smart strategic moves |
| 200 - 500 | 30 - 50+ | 🏆 Plays like a pro! |

> 📈 A `training_progress.png` chart is auto-saved every 10 games showing your AI's learning curve!

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) | Neural network & deep learning |
| ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) | Core programming language |
| ![Pygame](https://img.shields.io/badge/Pygame-00B140?logoColor=white) | Game environment & visuals |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) | Numerical computations |
| ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logoColor=white) | Training progress charts |
| ![HuggingFace](https://img.shields.io/badge/🤗_Hugging_Face-FFD21E?logoColor=black) | Model sharing & deployment |

---

## 🤗 Hugging Face

The trained model is available on Hugging Face for anyone to download and use!

```python
from huggingface_hub import hf_hub_download
import torch
from model import LinearQNet

# Download trained model
model_path = hf_hub_download(
    repo_id="Mohith-RB/snake-ai-pytorch",
    filename="model.pth"
)

# Load the AI brain
model = LinearQNet(11, 256, 3)
model.load_state_dict(torch.load(model_path))
model.eval()
print("Snake AI loaded! ✅")
```

---

## 🔑 Key Concepts

| Concept | Simple Meaning |
|---------|---------------|
| **Reinforcement Learning** | AI learns from rewards and penalties |
| **Deep Q-Learning** | AI remembers best actions using neural network |
| **Neural Network** | AI brain made of 3 layers |
| **Epsilon Greedy** | Balance between random exploration and smart moves |
| **Experience Replay** | AI learns from past memories in batches |
| **RL Environment** | The Snake Game world where AI lives |

---

## 📈 Training Tips

```bash
# For quick results (5-10 mins)
# Let it run for 200 games

# For impressive results (30-45 mins)  
# Let it run for 500+ games

# For best results (1-2 hours)
# Let it run for 1000+ games

# Stop training anytime with:
Ctrl + C
# Your best model is auto-saved! ✅
```

---

## 🏆 Hackathon

This project was built for the **Meta x PyTorch x Hugging Face Hackathon**
hosted by **Scaler School of Technology**.

> Built an RL Environment using PyTorch where an AI agent learns to play Snake through Deep Q-Learning — demonstrating core concepts of Reinforcement Learning, Neural Networks, and AI efficiency.

---

## 👨‍💻 Author

**Mohith-RB**

[![GitHub](https://img.shields.io/badge/GitHub-Mohith--RB-181717?style=for-the-badge&logo=github)](https://github.com/Mohith-RB)

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify and share!

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

Made with ❤️ using PyTorch & Reinforcement Learning

</div>