# 🧘 Real-Time Yoga Pose Trainer using MediaPipe & Computer Vision

> An AI-powered yoga trainer that detects your body pose in real time, compares it against a target yoga pose, scores your accuracy, and gives joint-level corrective feedback — all using your webcam.

---

## 📌 Project Overview

This project builds a **real-time pose coaching system** that acts as a virtual yoga instructor. Using **Google's MediaPipe Pose** library, it tracks **33 body landmarks** from a live webcam feed, computes joint angles, and compares them against a reference (target) yoga pose image.

The system then:
- **Scores** how closely the user's pose matches the target (via Cosine Similarity)
- **Highlights** incorrect joints on screen with red circles
- **Provides text feedback** telling the user exactly which body part to adjust (e.g., *"Extend the right arm at elbow"*)
- **Classifies** recognized poses by name (e.g., *Warrior II Pose*)
- **Visualizes** the full skeleton in 3D using Matplotlib

This goes beyond simple pose detection — it is a **pose coaching pipeline** that bridges computer vision and human biomechanics.

---

## 🧠 How It Works

```
Webcam / Image Input
        │
        ▼
  MediaPipe Pose Detection
  → Extract 33 Body Landmarks (x, y, z, visibility)
        │
        ▼
  Joint Angle Calculation
  → 8 key angles: elbow, shoulder, hip, knee (left + right)
  → Using arctan2 formula for precise angle in degrees
        │
        ▼
  ┌─────────────────────────────┐
  │  Target Pose (reference)   │  ← Loaded from yoga image
  │  extractKeypoint(path)     │
  └──────────────┬──────────────┘
                 │
        ▼
  Pose Comparison (2 methods)
  ├── Cosine Similarity on landmark coordinates → Similarity Score
  └── Angle Difference (% deviation per joint) → Correctness Score
        │
        ▼
  Feedback Generation
  → For each joint angle that deviates > 15° from target:
    ├── Red circle drawn on that joint
    └── Text instruction displayed on screen
        │
        ▼
  Pose Classification
  → Rule-based angle thresholds → Label (e.g., "Warrior II Pose")
        │
        ▼
  3D Skeleton Visualization
  → Plot 33 landmarks + 35 body segments in 3D using Matplotlib
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🎯 Real-time pose detection | 33 body landmarks tracked live via webcam using MediaPipe |
| 📐 Joint angle computation | 8 joint angles calculated using arctan2 for biomechanical accuracy |
| 📊 Cosine similarity scoring | Measures how close user's pose is to the target (0–1 scale) |
| 🔴 Joint-level feedback | Incorrect joints highlighted in red with text correction hints |
| 🏷️ Pose classification | Automatically identifies poses like Warrior II from angle thresholds |
| 🧱 3D skeleton visualization | Full body skeleton rendered in 3D with 35 bone segments |
| 🖼️ Side-by-side comparison | Target pose displayed alongside live webcam feed |
| 📁 Image & video support | Works on static images, video files, or live webcam feed |

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|----------|------------------|
| Language | Python 3 |
| Pose Estimation | MediaPipe Pose (Google) |
| Computer Vision | OpenCV (`cv2`) |
| Numerical Computing | NumPy, SciPy (`spatial.distance.cosine`) |
| Data Handling | Pandas |
| Visualization | Matplotlib (2D + 3D), Celluloid (animation) |
| UI / Display | PyShine (`pyshine`), OpenCV windows |
| Environment | Jupyter Notebook / Google Colab |

---

## 📂 Project Structure

```
yogatrainer/
│
├── demo_mediapipe_pose.ipynb     # Main notebook — full pipeline implementation
│
└── video/                        # Sample assets for testing
    ├── yoga25.jpg                # Example target pose (reference image)
    ├── yoga19.jpg                # Example user pose (for comparison)
    ├── yoga1.jpg → yoga24.jpg    # Additional yoga pose images
    ├── yoga_data/                # Frame-by-frame extracted yoga data
    │   └── 00000000.jpg → ...
    ├── dance.mp4                 # Sample dance video for pose extraction
    ├── walking.mp4               # Sample walking video
    ├── zumba.mp4                 # Sample zumba video
    └── out.jpg                   # Sample output frame
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.7+
- Webcam (for real-time mode)
- Jupyter Notebook or Google Colab

### 1. Clone the repository
```bash
git clone https://github.com/Sindhu2513/yogatrainer.git
cd yogatrainer
```

### 2. Install dependencies
```bash
pip install mediapipe opencv-python numpy pandas matplotlib scipy
pip install celluloid pyshine
```

### 3. Launch the notebook
```bash
jupyter notebook demo_mediapipe_pose.ipynb
```

---

## 🚀 Usage

### Mode 1: Compare Two Pose Images
```python
# Extract keypoints from target (reference) pose
x = extractKeypoint("video/yoga25.jpg")

# Extract keypoints from user's pose image
y = extractKeypoint("video/yoga19.jpg")

# Get cosine similarity score
score = dif_compare(x[1], y[1])

# Get joint angle deviation score
angle_diff = diff_compare_angle(x[2], y[2])
```

### Mode 2: Real-Time Webcam Coaching
```python
cap = cv2.VideoCapture(0)  # Open webcam

# Load target pose
x = extractKeypoint("video/yoga25.jpg")
angle_target = x[2]
point_target = x[1]

# Run live comparison loop
# → Detects pose each frame
# → Compares angles against target
# → Displays score + corrective feedback on screen
```

### Mode 3: Pose Classification (Webcam)
```python
# Detects and labels recognized poses in real time
frame, landmarks = detectPose(frame, pose, display=False)
frame, label = classifyPose(landmarks, frame, display=False)
# Displays label (e.g., "Warrior II Pose") on screen
```

### Mode 4: 3D Skeleton Visualization
```python
df1 = convert_data(x[0])   # Convert landmarks to DataFrame
visualization(df1)          # Renders full 3D skeleton with 35 bone segments
```

---

## 🔬 Core Algorithm Details

### 1. Landmark Extraction — `extractKeypoint(path)`
- Loads image → converts BGR → RGB
- Runs MediaPipe Pose with `min_detection_confidence=0.5`
- Extracts all 33 landmarks with (x, y, z, visibility)
- Computes 8 joint angles and overlays pose skeleton on image
- Returns: `[landmarks, keypoints_dict, angles_list, annotated_image]`

### 2. Joint Angle Calculation — `calculateAngle(a, b, c)`
```
angle = |arctan2(C.y − B.y, C.x − B.x) − arctan2(A.y − B.y, A.x − B.x)| × (180/π)
```
- Joint B is the vertex; A and C are the neighboring joints
- 8 angles tracked: right/left elbow, shoulder, hip, knee

### 3. Similarity Scoring — `dif_compare(x, y)`
- For each pair of landmarks, computes **cosine similarity** between coordinate vectors
- Final score: `√(2 × (1 − avg_cosine_similarity))` — lower is better (0 = perfect match)

### 4. Corrective Feedback — `compare_pose(image, angle_point, angle_user, angle_target)`
- Compares each of the 8 joint angles between user and target
- If deviation > **15°**: draws red circle on that joint + prints corrective instruction
- Example messages: *"Extend the right arm at elbow"*, *"Lift your right arm"*, *"Bend the right knee"*

### 5. Pose Classification — `classifyPose(landmarks, output_image)`
- Rule-based angle threshold system
- Example: Warrior II Pose detected when elbow angles are 160–195°, shoulder angles are 70–110°, and knee angle is 80–120°

---

## 📊 Supported Yoga Poses

| Pose | Detection Method |
|------|-----------------|
| Warrior II | Rule-based angle thresholds (8 joints) |
| General poses | Cosine similarity comparison against reference image |
| Custom poses | Add any reference image via `extractKeypoint()` |

---

## 🔮 Future Enhancements

- [ ] Add more named pose classifications (Tree, Downward Dog, Triangle, etc.)
- [ ] Build a **Streamlit or Flask web app** for browser-based use
- [ ] Add **audio feedback** for corrections (text-to-speech)
- [ ] Support **video file input** with per-frame scoring
- [ ] Train an **ML classifier** on pose data for more robust recognition
- [ ] Add a **pose history dashboard** to track user progress over sessions
- [ ] Integrate **rep counting** for fitness/workout tracking

---

## 🧩 Key Concepts for Interviews

**Q: How does the system compare poses?**  
Two methods are used: (1) **Cosine Similarity** on raw 3D landmark coordinates — measures overall body orientation; (2) **Angular deviation** on 8 computed joint angles — measures per-joint accuracy. Together they give both a holistic score and granular corrective feedback.

**Q: Why MediaPipe over OpenPose?**  
MediaPipe Pose runs in real time on CPU without a GPU, making it practical for deployment. It provides 33 landmarks including face, hands, and feet — significantly more than older pose models.

**Q: How is feedback localized to a joint?**  
Each joint angle is compared with a 15° tolerance band. If the user's angle falls outside `[target − 15°, target + 15°]`, the system flags that joint, draws a red circle at its pixel coordinates on the frame, and displays a human-readable correction.

---

## 👩‍💻 Author

**Sindhu Paladi**  
B.Tech CSE, GNITC Hyderabad | AI/ML & Full-Stack Developer  
🔗 [GitHub](https://github.com/Sindhu2513) · [LinkedIn](https://www.linkedin.com/in/sindhu-paladi-545002262) · [Portfolio](https://sindhu2513-portfolio.vercel.app)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
