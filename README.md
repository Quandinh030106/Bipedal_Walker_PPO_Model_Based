# 🤖 Bipedal Walker PPO - Model-Based Reinforcement Learning

Nghiên cứu và triển khai thuật toán **Model-Based Reinforcement Learning (World Model)** kết hợp **Proximal Policy Optimization (PPO)** từ đầu (from scratch) bằng PyTorch để huấn luyện robot hai chân tự học đi bộ trên môi trường `BipedalWalker-v3` (Gymnasium Box2D).

---

## 💡 Quá trình Chuyển đổi Dự án (Model-Free ➔ Model-Based)

Ban đầu, đồ án được xây dựng dựa trên hướng tiếp cận **Model-Free PPO** truyền thống. Tuy nhiên, dưới sự hướng dẫn và gợi ý chuyên môn từ giảng viên **thầy Lương Ngọc Hoàng**, nhóm chúng em đã nghiên cứu cải tiến và chuyển đổi hoàn toàn kiến trúc đồ án sang hướng **Model-Based RL (Dynamics World Model)**.

### Lý do cải tiến:
*   **Sample Efficiency (Hiệu quả sử dụng mẫu):** Hướng tiếp cận Model-Free đòi hỏi hơn 2.000.000 bước tương tác thật với simulator. Đối với các hệ thống robot vật lý ngoài thực tế (Sim-to-Real), việc ngã liên tục hàng triệu lần để tự học là bất khả thi và gây hỏng hóc phần cứng.
*   **World Model (Mô hình thế giới):** Bằng cách huấn luyện một mạng Neural độc lập đóng vai trò giả lập lại cơ học vật lý của Box2D, robot có thể tự huấn luyện và học đi bộ trong **"trí tưởng tượng" (Imagined Rollouts)** của nó trước khi thực thi ngoài thế giới thật.

---

## 🛠️ Pipeline Tổng quan của Model-Based RL

```
1. [Tương tác thật (150 Episodes)] ➔ Thu thập tập dữ liệu transitions (s_t, a_t, s_t+1, r_t)
                    ↓
2. [Dynamics Model Network] ➔ Huấn luyện học quy luật vật lý bằng hàm MSE Loss
                    ↓
3. [Môi trường Tưởng tượng (Imagined Env)] ➔ Giả lập môi trường ảo dựa trên Dynamics Model đã học
                    ↓
4. [Huấn luyện PPO Agent] ➔ Agent tương tác và học đi bộ hoàn toàn trong Imagined Env (Dyna-style)
                    ↓
5. [Đánh giá (Evaluate)] ➔ Kiểm tra chính sách học ảo trên Simulator Gym/Box2D thật
```

*   **Dyna-style Update:** Để triệt tiêu hiện tượng sai số tích lũy (*compounding error*), cứ sau mỗi 50 bước thời gian tưởng tượng ảo, robot sẽ được đồng bộ lại (reset) bằng một trạng thái khởi đầu thật từ Simulator.

---

## 📊 Kết quả đạt được

### 1. Độ chính xác của Dynamics Model (Học vật lý)
*   **Dữ liệu thu thập:** `219,920` transitions thực tế.
*   **State MSE (Sai số dự đoán trạng thái):** **`0.037`** (~97% chính xác so với vật lý Box2D thật).
*   **Reward MSE (Sai số dự đoán phần thưởng):** **`0.131`**.
*   *Đồ thị hàm mất mát:* Được lưu tại [runs/dynamics_training_loss.png](runs/dynamics_training_loss.png).

### 2. Huấn luyện Agent ảo
*   Agent PPO hoàn thành `10,035` episodes ảo (500k timesteps ảo).
*   Reward ảo đạt mức ổn định `~13.5` điểm cho mỗi chuỗi tưởng tượng 50 bước (không bị ngã ảo).

### 3. Thử thách học thuật (Compounding Error)
Khi kiểm tra Agent học ảo trên Simulator thật, robot đi được khoảng 60-65 bước đầu trước khi vấp ngã (Reward trung bình: `-114.21`). Hiện tượng này minh chứng cho hai khái niệm học thuật kinh điển trong Model-Based RL:
*   **Sai số tích lũy (Compounding Error):** Sai số nhỏ của bước dự đoán trước làm lệch pha trạng thái dự đoán sau, dẫn đến "ảo giác" của robot.
*   **Khai thác lỗ hổng mô hình (Model Exploitation):** Agent tối ưu hóa hành động dựa trên những điểm dự báo sai của Dynamics Model.

---

## 🚀 Hướng dẫn Cài đặt & Chạy huấn luyện

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Huấn luyện Dynamics Model (Học mô hình vật lý thế giới)
Chạy lệnh sau để thu thập dữ liệu và huấn luyện mô hình thế giới:
```bash
python train_world_model.py
```
*Kết quả:* Lưu mô hình tại `models/dynamics_model.pth` và vẽ đồ thị loss tại `runs/dynamics_training_loss.png`.

### Bước 3: Huấn luyện PPO Agent trong thế giới ảo
Huấn luyện Agent đi bộ bằng cách tương tác với mô hình thế giới vừa học được:
```bash
python train_model_based_ppo.py
```
*Kết quả:* Lưu mô hình tại `models/best_model_based_ppo.pth`.

### Bước 4: Đánh giá mô hình ảo ngoài môi trường thật
Kiểm tra dáng đi của robot trên Simulator thật:
```bash
python evaluate.py --model models/best_model_based_ppo.pth --episodes 3
```

### Bước 5: Quay video robot đối phó với gió ngang (Wind Disturbance)
Thử nghiệm độ bền vững của chính sách dưới tác động của lực gió cản hoặc gió đẩy:
```bash
# Quay video robot đi chống gió ngược (-2.0)
python evaluate_wind.py --wind -2.0 --episodes 1

# Xem trực tiếp robot chạy trên Pygame dưới tác động của gió xuôi (3.0)
python evaluate_wind.py --wind 3.0 --episodes 1 --no-record
```
*Kết quả:* Video được xuất ra tại thư mục `videos_wind/`.

---

## 📂 Cấu trúc thư mục dự án

```
├── src/
│   ├── config.py          # Cấu hình hyperparameters & thiết lập Model-Based
│   ├── actor_critic.py    # Mạng Neural Actor-Critic cho Agent
│   ├── buffer.py          # Rollout Buffer lưu trữ quỹ đạo & tính toán GAE
│   ├── agent.py           # Logic tối ưu hóa PPO
│   ├── utils.py           # Bộ chuẩn hóa dữ liệu & lưu checkpoint
│   ├── world_model.py     # [NEW] DynamicsModel & ImaginedEnv ảo
│   └── train.py           # Trình huấn luyện Model-Free gốc
├── train_world_model.py   # [NEW] Thu thập dữ liệu & Huấn luyện mô hình thế giới
├── train_model_based_ppo.py # [NEW] Huấn luyện PPO Agent trong môi trường ảo
├── evaluate.py            # Đánh giá Agent ngoài môi trường thật & quay video
├── evaluate_wind.py       # [NEW] Đánh giá Agent dưới tác động của gió ngang
├── web_app/               # Web Telemetry Stress Lab Dashboard (FastAPI)
├── models/                # Checkpoints mô hình (.pth)
└── runs/                  # TensorBoard logs & Đồ thị Loss
```

---

## 📚 Tài liệu tham khảo
*   Sutton & Barto (2018) — [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (Dyna architecture)
*   Janner et al. (2019) — [*When to Trust Your Model: Model-Based Policy Optimization (MBPO)*](https://arxiv.org/abs/1906.08253)
*   Ha & Schmidhuber (2018) — [*World Models*](https://arxiv.org/abs/1803.10122)
*   Schulman et al. (2017) — [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347)