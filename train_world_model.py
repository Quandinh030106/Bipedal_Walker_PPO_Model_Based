import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

# Thêm thư mục hiện tại vào sys.path để import src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.agent import PPOAgent
from src.utils import RunningMeanStd, load_checkpoint
from src.world_model import DynamicsModel

# ----------------- 1. Dataset class cho Dynamics Model -----------------
class TransitionDataset(Dataset):
    def __init__(self, states, actions, next_states, rewards):
        self.states = torch.tensor(states, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.float32)
        # Học sai khác trạng thái (Residuals) thay vì trạng thái tiếp theo trực tiếp
        self.state_diffs = torch.tensor(next_states - states, dtype=torch.float32)
        self.rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.states)
        
    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx], self.state_diffs[idx], self.rewards[idx]


# ----------------- 2. Thu thập dữ liệu từ môi trường thật -----------------
def collect_data(num_episodes=150, ppath="models/best_model.pth"):
    print(f"[*] Bat dau thu thap du lieu tu moi truong that qua {num_episodes} episodes...")
    env = gym.make(Config.ENV_NAME)
    
    # Thử load checkpoint PPO cũ để lấy dữ liệu chất lượng cao (robot đi vững)
    agent = PPOAgent(Config.STATE_DIM, Config.ACTION_DIM)
    running_ms = RunningMeanStd(shape=(Config.STATE_DIM,)) if Config.NORMALIZE_OBS else None
    
    has_policy = False
    try:
        load_checkpoint(agent, running_ms, ppath, Config.DEVICE)
        agent.network.eval()
        has_policy = True
        print("[+] Da tai checkpoint PPO thanh cong. Thu thap ca quy dao robot di vung.")
    except FileNotFoundError:
        print("[!] Khong tim thay checkpoint PPO cu. Thu thap bang hanh dong ngau nhien.")
        
    states, actions, next_states, rewards = [], [], [], []
    
    for ep in range(num_episodes):
        state, info = env.reset()
        done = False
        
        while not done:
            if has_policy and np.random.rand() < 0.60:
                if Config.NORMALIZE_OBS:
                    std = np.sqrt(running_ms.var + 1e-8)
                    state_norm = (state - running_ms.mean) / std
                    state_norm = np.clip(state_norm, -Config.CLIP_OBS, Config.CLIP_OBS)
                else:
                    state_norm = state
                
                state_t = torch.as_tensor(state_norm, dtype=torch.float32, device=Config.DEVICE).unsqueeze(0)
                with torch.no_grad():
                    action_mean = agent.network.actor_mean(state_t)
                    action = action_mean.squeeze(0).cpu().numpy()
                clipped_action = np.clip(action, -1.0, 1.0)
            else:
                clipped_action = env.action_space.sample()
                
            next_state, reward, terminated, truncated, info = env.step(clipped_action)
            done = terminated or truncated
            
            states.append(state)
            actions.append(clipped_action)
            next_states.append(next_state)
            rewards.append(reward)
            
            state = next_state
            
        if (ep + 1) % 30 == 0:
            print(f" -> Thu thap duoc {len(states)} transitions tu {ep + 1} episodes...")
            
    env.close()
    print(f"[SUCCESS] Hoan thanh thu thap. Tong so transitions: {len(states)}\n")
    return np.array(states), np.array(actions), np.array(next_states), np.array(rewards)


# ----------------- 3. Huấn luyện Dynamics Model -----------------
def train_world_model():
    states, actions, next_states, rewards = collect_data(num_episodes=Config.OFFLINE_EPISODES)
    
    dataset = TransitionDataset(states, actions, next_states, rewards)
    dataloader = DataLoader(dataset, batch_size=Config.DYNAMICS_BATCH_SIZE, shuffle=True)
    
    model = DynamicsModel(Config.STATE_DIM, Config.ACTION_DIM, Config.DYNAMICS_HIDDEN_DIM).to(Config.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=Config.DYNAMICS_LR)
    
    criterion_state = nn.MSELoss()
    criterion_reward = nn.MSELoss()
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("runs", exist_ok=True)
    
    losses = []
    state_losses = []
    reward_losses = []
    
    print(f"[*] Bat dau huan luyen Dynamics Model trong {Config.DYNAMICS_EPOCHS} epochs...")
    model.train()
    
    for epoch in range(Config.DYNAMICS_EPOCHS):
        epoch_loss = 0.0
        epoch_state_loss = 0.0
        epoch_reward_loss = 0.0
        
        for batch_states, batch_actions, batch_state_diffs, batch_rewards in dataloader:
            batch_states = batch_states.to(Config.DEVICE)
            batch_actions = batch_actions.to(Config.DEVICE)
            batch_state_diffs = batch_state_diffs.to(Config.DEVICE)
            batch_rewards = batch_rewards.to(Config.DEVICE)
            
            optimizer.zero_grad()
            
            pred_state_diffs, pred_rewards = model(batch_states, batch_actions)
            
            loss_state = criterion_state(pred_state_diffs, batch_state_diffs)
            loss_reward = criterion_reward(pred_rewards, batch_rewards) * 5.0
            
            loss = loss_state + loss_reward
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_state_loss += loss_state.item()
            epoch_reward_loss += loss_reward.item() / 5.0
            
        avg_loss = epoch_loss / len(dataloader)
        avg_state_loss = epoch_state_loss / len(dataloader)
        avg_reward_loss = epoch_reward_loss / len(dataloader)
        
        losses.append(avg_loss)
        state_losses.append(avg_state_loss)
        reward_losses.append(avg_reward_loss)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f" Epoch {epoch+1:2d}/{Config.DYNAMICS_EPOCHS} | Total Loss: {avg_loss:.6f} | State MSE: {avg_state_loss:.6f} | Reward MSE: {avg_reward_loss:.6f}")
            
    model_save_path = "models/dynamics_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"\n[+] Da luu checkpoint Dynamics Model tai: '{model_save_path}'")
    
    plt.figure(figsize=(10, 5))
    plt.plot(losses, label="Total Loss", color="blue", linewidth=2)
    plt.plot(state_losses, label="State Diff MSE", color="orange", linestyle="--")
    plt.plot(reward_losses, label="Reward MSE", color="green", linestyle=":")
    plt.title("Dynamics Model Training Loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    chart_path = "runs/dynamics_training_loss.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"[SUCCESS] Da ve bieu do Loss va luu tai: '{chart_path}'\n")

if __name__ == "__main__":
    train_world_model()
