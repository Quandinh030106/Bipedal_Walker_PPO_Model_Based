import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from src.config import Config

class DynamicsModel(nn.Module):
    """
    Dynamics Model (World Model) học cơ chế vật lý của môi trường.
    Nhận đầu vào: Trạng thái hiện tại s_t (24 chiều) + Hành động a_t (4 chiều)
    Dự đoán đầu ra: Sự thay đổi trạng thái delta_s_t (24 chiều) và Phần thưởng r_t (1 chiều)
    """
    def __init__(self, state_dim=24, action_dim=4, hidden_dim=512):
        super(DynamicsModel, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, state_dim + 1)  # state_diff (24) + reward (1)
        )
        
    def forward(self, state, action):
        # Ghép trạng thái và hành động làm đầu vào
        x = torch.cat([state, action], dim=-1)
        output = self.net(x)
        
        # Tách biệt dự đoán thay đổi trạng thái và phần thưởng
        state_diff = output[..., :-1]
        reward = output[..., -1:]
        
        return state_diff, reward


class ImaginedEnv:
    """
    Môi trường Tưởng tượng (Imagined Environment) sử dụng Dynamics Model
    để giả lập các chuyển trạng thái mà không cần tương tác thật với simulator Box2D.
    """
    def __init__(self, dynamics_model, device=Config.DEVICE):
        self.model = dynamics_model.to(device)
        self.model.eval()
        self.device = device
        
        self.current_state = None
        self.steps = 0
        self.max_imagined_steps = Config.IMAGINED_ROLLOUT_LIMIT
        
    def reset(self, initial_state):
        """
        Khởi tạo lại trạng thái tưởng tượng bằng một trạng thái khởi đầu thật từ Gym.
        Điều này giúp robot bắt đầu tưởng tượng từ một tư thế đứng thực tế.
        """
        self.current_state = np.array(initial_state, dtype=np.float32)
        self.steps = 0
        return self.current_state, {}
        
    def step(self, action):
        """
        Dự đoán trạng thái tiếp theo và phần thưởng bằng Dynamics Model
        """
        self.steps += 1
        
        # Chuyển đổi dữ liệu sang Tensor để đưa vào mạng Neural
        state_t = torch.as_tensor(self.current_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            state_diff_t, reward_t = self.model(state_t, action_t)
            
            # Đưa kết quả về numpy
            state_diff = state_diff_t.squeeze(0).cpu().numpy()
            reward = float(reward_t.squeeze(0).cpu().numpy()[0])
            
        # Áp dụng dự đoán sai số (Residual prediction)
        next_state = self.current_state + state_diff
        
        # Lưu lại trạng thái hiện tại
        self.current_state = next_state
        
        # Kết thúc chu kỳ tưởng tượng khi vượt quá giới hạn bước để tránh sai số tích lũy quá lớn
        # Hoặc nếu phát hiện robot ngã (reward quá âm - thường là dưới -80)
        terminated = False
        truncated = False
        
        if self.steps >= self.max_imagined_steps:
            truncated = True
        if reward < -80.0:
            terminated = True
            
        return next_state, reward, terminated, truncated, {}
