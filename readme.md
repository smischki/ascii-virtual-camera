# ASCII Virtual Camera

Turn yourself into live ASCII art, with the background removed, and use it as your camera in Zoom, Teams, Discord or any other video app.

Each webcam frame is passed through Robust Video Matting (RVM), a neural network made for separating people from the background in video, so only you become characters while the background stays black. Because RVM remembers previous frames, and the program adds its own smoothing on top, the outline and the characters stay steady instead of flickering. The ASCII image is built in real time from pre-drawn character tiles with NumPy, without drawing each character separately, and is sent straight to a virtual camera with `pyvirtualcam`, so video apps can pick it like a normal webcam. Everything runs locally on your computer.

<!-- Add a screenshot or GIF here -->

## Requirements

- Python 3.10 to 3.12 recommended (some packages may not support the very newest Python yet)
- A webcam
- [OBS Studio](https://obsproject.com) installed, for its virtual camera driver (on macOS 13 or later, OBS 30 or later)

## Setup

**1. Create a virtual environment and install the packages**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python numpy onnxruntime pyvirtualcam
```

**2. Download the RVM model** into the project folder

```bash
curl -L -O https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx
```

**3. Install the OBS virtual camera (macOS, one time only)**

1. Install OBS and move it into the **Applications** folder.
2. Open OBS and click **Start Virtual Camera**.
3. If macOS blocks it, allow it in **System Settings → General → Login Items & Extensions → Camera Extensions**, then restart OBS.
4. Click **Stop Virtual Camera** and quit OBS.

## Usage

```bash
source .venv/bin/activate
python camera.py
```

Then choose **OBS Virtual Camera** as your camera in your video app. If it doesn't appear, restart the video app.

- A preview window shows what's being sent.
- Press **q** in the preview window to quit.
- OBS must be **closed** while the script runs, because only one program can use the virtual camera at a time.

The first time, macOS asks for camera permission for the app running Python (Terminal or VS Code). If the camera doesn't open, allow it in **System Settings → Privacy & Security → Camera** and restart that app.

## How it works

Every frame goes through these steps:

1. **Capture:** grab a frame from the webcam (1280 × 720) and mirror it.
2. **Find the person:** shrink the frame to 640 × 360 and run **Robust Video Matting**. The model returns an **alpha mask**: for every pixel, how much of it belongs to the person, from 0 to 1.
3. **Shrink to the character grid:** the frame and the mask are both shrunk to one pixel per character (160 × 45), averaging each block.
4. **Decide which cells are "person":** a cell turns on above 0.6 and off below 0.4, and keeps its previous state in between, so the outline doesn't flicker.
5. **Pick characters:** each cell's brightness (averaged over time to reduce jitter) chooses a character from a dark-to-bright ramp. Background cells get a blank.
6. **Build the image:** each character was drawn once at startup as a small image tile. NumPy picks the right tile for every cell at once and stitches them into one 1280 × 720 image.
7. **Send:** the image goes to the virtual camera and the preview window.

### Robust Video Matting

Unlike models that treat every frame on its own, RVM is a **recurrent** network: it passes a memory from one frame to the next (the four `r1i` to `r4i` inputs in the code). This keeps the mask stable and lets it handle unclear frames, such as motion blur. It is a **matting** model, so it estimates how much of each pixel belongs to the person, which gives finer edges than a simple person/background decision.

### The tile trick

Drawing thousands of characters every frame in Python would be slow. Instead, every character in the ramp is drawn once at startup as a small image. Each frame, a grid of character positions selects all the tiles at once (`tiles[idx]`), and `transpose` plus `reshape` arrange them into a single image. Replacing loops with whole-array operations like this (vectorisation) is what makes it run in real time.

## Settings

Change these at the top of `camera.py`:

| Setting | What it does |
|---|---|
| `COLS` | Characters per row. With `CELL_W`, decides the image width (`COLS × CELL_W` should be 1280). |
| `CELL_W`, `CELL_H` | Size of one character in pixels. Rows are chosen to keep the picture's shape. |
| `RAMP` | Characters from dark to bright. |
| `GREEN` | Character colour, in OpenCV's blue, green, red order. |
| `MODEL_W`, `MODEL_H` | Size of the frame given to RVM. Smaller is faster. |
| `DOWNSAMPLE` | How much RVM shrinks its input internally. Aim for 256 to 512 pixels wide. |
| `BRIGHT_KEEP` | How much brightness is smoothed over time. Higher is steadier but slower. |
| `ON`, `OFF` | Thresholds for a cell to switch on and off. Raise them to remove more background. |

The output must be exactly 1280 × 720 for the virtual camera. With `COLS = 160` and 8 × 16 cells, a 16:9 webcam gives exactly that.

## Troubleshooting

- **"Could not open the camera":** allow camera access for Terminal or VS Code in System Settings, and close other apps using the camera.
- **"OBS Virtual Camera is not installed":** install it from OBS (Setup, step 3), and make sure OBS is in the Applications folder.
- **Background showing through:** raise `ON` and `OFF`, light yourself from the front, and use a plain background.
- **Slow:** lower `MODEL_W` and `MODEL_H` (for example 480 × 270, with `DOWNSAMPLE = 1.0`).

## Project history

This project grew step by step:

1. **Brightness-only ASCII** of the whole webcam image
2. **MediaPipe selfie segmentation** to remove the background, plus the **hand** and **pose** trackers to add back hands and arms the segmenter missed, with mask smoothing and thresholds against flicker
3. **Robust Video Matting**, which replaced all three MediaPipe models with one video-aware network and gave cleaner, steadier results

## Credits

- [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) by Shanchuan Lin et al., from the paper *Robust High-Resolution Video Matting with Temporal Guidance*. Check its license before using it in your own projects.
- [OpenCV](https://opencv.org), [NumPy](https://numpy.org), [ONNX Runtime](https://onnxruntime.ai) and [pyvirtualcam](https://github.com/letmaik/pyvirtualcam)

## Privacy

All processing happens locally. No video is recorded, stored or uploaded by this program.
