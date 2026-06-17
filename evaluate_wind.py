import os
import sys
import glob
import shutil
import torch
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

# Thêm đường dẫn dự án vào sys.path để import src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.agent import PPOAgent
from src.utils import RunningMeanStd, load_checkpoint

def evaluate_wind(model_path="models/best_model.pth", num_episodes=3, record=True, wind=0.0, output_dir="videos_wind"):
    print("=== STARTING PPO ROBOT WIND ROBUSTNESS EVALUATION ===")
    print(f"[*] Configuration: Wind Force = {wind:.2f} | Episodes = {num_episodes} | Record = {record}")
    
    # 1. Tạo thư mục chứa video đầu ra nếu chọn record
    if record:
        os.makedirs(output_dir, exist_ok=True)
    
    # 2. Khởi tạo môi trường
    render_mode = "rgb_array" if record else "human"
    
    try:
        env = gym.make(Config.ENV_NAME, render_mode=render_mode)
    except Exception as e:
        print(f"[!] Cannot initialize environment with render_mode='{render_mode}': {e}")
        print("[!] Tip: Ensure pygame and Box2D are installed correctly.")
        return
    
    # Sử dụng RecordVideo wrapper nếu record=True
    if record:
        # Sử dụng prefix tên video thể hiện mức độ gió để dễ nhận biết
        wind_str = f"wind_{wind:.1f}".replace(".", "_").replace("-", "neg_")
        print(f"[*] Activating RecordVideo. Videos will be exported to: {output_dir}")
        env = RecordVideo(
            env, 
            video_folder=output_dir,
            episode_trigger=lambda x: True,
            name_prefix=f"eval_bipedal_{wind_str}"
        )
        
    # 3. Khởi tạo Agent và RunningMeanStd
    agent = PPOAgent(Config.STATE_DIM, Config.ACTION_DIM)
    running_ms = RunningMeanStd(shape=(Config.STATE_DIM,)) if Config.NORMALIZE_OBS else None
    
    # 4. Tải checkpoint trọng số và trạng thái chuẩn hóa
    try:
        load_checkpoint(agent, running_ms, model_path, Config.DEVICE)
    except FileNotFoundError:
        print(f"\n[!] ERROR: Checkpoint not found at: '{model_path}'")
        print("[!] You need to train the model first or place the best_model.pth inside models/ folder!")
        env.close()
        return
        
    # Chuyển mạng sang chế độ đánh giá (Evaluation Mode)
    agent.network.eval()
    
    episode_rewards = []
    
    # 5. Khởi chạy chu kỳ đánh giá
    for ep in range(num_episodes):
        state, info = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        
        while not done:
            # 5.1. Chuẩn hóa trạng thái (Evaluation mode - chỉ chuẩn hóa tĩnh, không cập nhật mean/var)
            if Config.NORMALIZE_OBS:
                std = np.sqrt(running_ms.var + 1e-8)
                state_norm = (state - running_ms.mean) / std
                state_norm = np.clip(state_norm, -Config.CLIP_OBS, Config.CLIP_OBS)
            else:
                state_norm = state
                
            # 5.2. Lựa chọn hành động tối ưu (Deterministic Action - lấy Actor Mean trực tiếp)
            state_t = torch.as_tensor(state_norm, dtype=torch.float32, device=Config.DEVICE).unsqueeze(0)
            with torch.no_grad():
                action_mean = agent.network.actor_mean(state_t)
                action = action_mean.squeeze(0).cpu().numpy()
                
            clipped_action = np.clip(action, -1.0, 1.0)
            
            # 5.3. Inject lực gió vào khớp hông (hip joints ở chỉ số 0 và 2 của action)
            if wind != 0.0:
                wind_effect = float(wind) * 0.1
                clipped_action[0] = np.clip(clipped_action[0] + wind_effect, -1.0, 1.0)
                clipped_action[2] = np.clip(clipped_action[2] + wind_effect, -1.0, 1.0)
            
            # 5.4. Tương tác với môi trường Gym
            next_state, reward, terminated, truncated, info = env.step(clipped_action)
            done = terminated or truncated
            
            ep_reward += reward
            state = next_state
            steps += 1
            
        episode_rewards.append(ep_reward)
        print(f" -> Episode {ep + 1}: Reward = {ep_reward:7.2f} | Steps = {steps:4d}")
        
    env.close()
    
    mean_reward = np.mean(episode_rewards)
    print(f"\n[+] Wind evaluation completed.")
    print(f"[+] Mean reward under wind force {wind:.2f}: {mean_reward:.2f}")
    
    if record:
        print(f"[SUCCESS] Videos saved successfully in directory: '{output_dir}/'")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate PPO Agent under Wind Disturbances on Gym BipedalWalker-v3")
    parser.add_argument("--model", type=str, default="models/best_model.pth", help="Path to the model .pth file")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to evaluate")
    parser.add_argument("--wind", type=float, default=0.0, help="Wind force parameter (positive = tailwind, negative = headwind)")
    parser.add_argument("--no-record", action="store_true", help="If set, open Pygame window to watch live instead of recording video")
    parser.add_argument("--output-dir", type=str, default="videos_wind", help="Directory where recorded videos will be saved")
    
    args = parser.parse_args()
    
    evaluate_wind(
        model_path=args.model,
        num_episodes=args.episodes,
        record=not args.no_record,
        wind=args.wind,
        output_dir=args.output_dir
    )
