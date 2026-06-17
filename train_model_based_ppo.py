import os
import sys
import time
import torch
import numpy as np
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

# Đảm bảo import được các module từ thư mục src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.buffer import RolloutBuffer
from src.agent import PPOAgent
from src.utils import RunningMeanStd, save_checkpoint, RewardNormalizer
from src.world_model import DynamicsModel, ImaginedEnv

def train_model_based_ppo():
    # 1. Khoi tao TensorBoard Writer rieng cho Model-Based
    run_name = f"runs/{Config.ENV_NAME}_ModelBased_PPO_{int(time.time())}"
    writer = SummaryWriter(run_name)
    print(f"[*] Khoi dong huan luyen Model-Based PPO. Ghi log TensorBoard tai: {run_name}")
    
    # 2. Thiet lap hat giong ngau nhien
    np.random.seed(Config.SEED)
    torch.manual_seed(Config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(Config.SEED)
        
    # 3. Khoi tao moi truong that (chi dung de lay trang thai khoi dau chuan vat ly khi reset)
    env_real = gym.make(Config.ENV_NAME)
    
    # 4. Load Dynamics Model da duoc huan luyen truoc do
    dynamics_net = DynamicsModel(Config.STATE_DIM, Config.ACTION_DIM, Config.DYNAMICS_HIDDEN_DIM).to(Config.DEVICE)
    model_path = "models/dynamics_model.pth"
    try:
        dynamics_net.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
        print(f"[+] Tai thanh cong Dynamics World Model tu: '{model_path}'")
    except FileNotFoundError:
        print(f"[!] LOI: Khong tim thay Dynamics Model tai: '{model_path}'")
        print("[!] Ban can chay 'python train_world_model.py' truoc de hoc mo hinh vat ly the gioi!")
        env_real.close()
        return
        
    # Khoi tao moi truong tuong tuong ao dua tren Dynamics Model
    env_imagined = ImaginedEnv(dynamics_net, device=Config.DEVICE)
    
    # 5. Khoi tao Agent, Buffer, Normalizer
    agent = PPOAgent(Config.STATE_DIM, Config.ACTION_DIM)
    buffer = RolloutBuffer(
        buffer_size=Config.NUM_STEPS,
        state_dim=Config.STATE_DIM,
        action_dim=Config.ACTION_DIM,
        device=Config.DEVICE
    )
    running_ms = RunningMeanStd(shape=(Config.STATE_DIM,)) if Config.NORMALIZE_OBS else None
    reward_normalizer = RewardNormalizer(gamma=Config.GAMMA) if Config.NORMALIZE_REWARDS else None
    
    # 6. Khoi tao bien trang thai huan luyen
    TOTAL_STEPS = 500_000
    global_step = 0
    update_idx = 0
    episode_idx = 0
    best_mean_reward = -100.0
    
    recent_rewards = []
    
    # Reset moi truong that de lay trang thai khoi dau, sau do truyen vao moi truong ao
    real_state, info = env_real.reset(seed=Config.SEED)
    state, _ = env_imagined.reset(real_state)
    
    if Config.NORMALIZE_OBS:
        state_norm = running_ms.normalize(state, clip_val=Config.CLIP_OBS)
    else:
        state_norm = state
        
    episode_reward = 0.0
    episode_len = 0
    
    start_time = time.time()
    
    # 7. Vong lap huan luyen chinh tren moi truong tuong tuong
    try:
        while global_step < TOTAL_STEPS:
            # Thu thap rollout tu moi truong ao
            for t in range(Config.NUM_STEPS):
                global_step += 1
                episode_len += 1
                
                # Chon hanh dong
                action, log_prob, _, value = agent.select_action(state_norm)
                clipped_action = np.clip(action, -1.0, 1.0)
                
                # Buoc di TUONG TUONG bang Dynamics Model
                next_state, reward, terminated, truncated, info = env_imagined.step(clipped_action)
                done = terminated or truncated
                
                if Config.NORMALIZE_REWARDS:
                    reward_norm = reward_normalizer.normalize(reward, done)
                else:
                    reward_norm = reward
                    
                buffer.store(state_norm, action, log_prob, reward_norm, done, value[0])
                
                episode_reward += reward
                state = next_state
                
                if Config.NORMALIZE_OBS:
                    state_norm = running_ms.normalize(state, clip_val=Config.CLIP_OBS)
                else:
                    state_norm = state
                    
                # Xuly khi ket thuc chu ky tuong tuong (hoac nga ao)
                if done:
                    episode_idx += 1
                    recent_rewards.append(episode_reward)
                    if len(recent_rewards) > 10:
                        recent_rewards.pop(0)
                        
                    mean_reward_10 = np.mean(recent_rewards)
                    
                    print(
                        f"[Step: {global_step:06d}] "
                        f"Episode ao {episode_idx:04d}: Reward ao = {episode_reward:7.2f} | "
                        f"Len = {episode_len:3d} | "
                        f"Mean(10) = {mean_reward_10:7.2f}"
                    )
                    
                    writer.add_scalar("charts/imagined_episodic_reward", episode_reward, global_step)
                    writer.add_scalar("charts/imagined_episodic_length", episode_len, global_step)
                    writer.add_scalar("charts/imagined_mean_reward_10", mean_reward_10, global_step)
                    
                    # Reset: Lay trang thai tu Gym that, dua vao moi truong ao de chong sai so tich luy
                    real_state, info = env_real.reset()
                    state, _ = env_imagined.reset(real_state)
                    
                    if Config.NORMALIZE_OBS:
                        state_norm = running_ms.normalize(state, clip_val=Config.CLIP_OBS)
                    else:
                        state_norm = state
                        
                    episode_reward = 0.0
                    episode_len = 0
                    
            # 8. Tinh toan GAE va Cap nhat PPO
            _, _, _, next_val = agent.select_action(state_norm)
            buffer.compute_returns_and_advantages(
                next_value=next_val[0],
                next_done=done,
                gamma=Config.GAMMA,
                gae_lambda=Config.GAE_LAMBDA
            )
            
            losses = agent.update(buffer, lr_now=Config.LEARNING_RATE)
            update_idx += 1
            
            writer.add_scalar("losses/policy_loss", losses['policy_loss'], global_step)
            writer.add_scalar("losses/value_loss", losses['value_loss'], global_step)
            writer.add_scalar("losses/entropy_loss", losses['entropy_loss'], global_step)
            writer.add_scalar("losses/total_loss", losses['total_loss'], global_step)
            
            sps = int(global_step / (time.time() - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            
            # 9. Luu checkpoint Model-Based PPO rieng biet
            if len(recent_rewards) > 0:
                current_mean = np.mean(recent_rewards)
                if current_mean > best_mean_reward:
                    best_mean_reward = current_mean
                    save_checkpoint(agent, running_ms, episode_idx, "models/best_model_based_ppo.pth", reward_normalizer=reward_normalizer)
                    
                if update_idx % 20 == 0:
                    save_checkpoint(agent, running_ms, episode_idx, "models/latest_model_based_ppo.pth", reward_normalizer=reward_normalizer)
            
            buffer.clear()
            
    except KeyboardInterrupt:
        print("\n[!] Dung huan luyen boi nguoi dung (Ctrl+C). Luu tien trinh...")
    finally:
        save_checkpoint(agent, running_ms, episode_idx, "models/latest_model_based_ppo.pth", reward_normalizer=reward_normalizer)
        if not os.path.exists("models/best_model_based_ppo.pth"):
            save_checkpoint(agent, running_ms, episode_idx, "models/best_model_based_ppo.pth", reward_normalizer=reward_normalizer)
            
        env_real.close()
        writer.close()
        print("[SUCCESS] Da luu mo hinh PPO Model-Based hoan thanh tai thu muc models/ !")

if __name__ == "__main__":
    train_model_based_ppo()
