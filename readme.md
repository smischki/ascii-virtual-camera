# ASCII Virtual Camera

Turn yourself into live ASCII art, with the background removed, and use it as your camera in Zoom, Teams, Discord or any other video app.

Each webcam frame is passed through Robust Video Matting (RVM), a neural network made for separating people from the background in video, so only you become characters while the background stays black. Because RVM remembers previous frames, and the program adds its own smoothing on top, the outline and the characters stay steady instead of flickering. The ASCII image is built in real time from pre-drawn character tiles with NumPy, without drawing each character separately, and is sent straight to a virtual camera with `pyvirtualcam`, so video apps can pick it like a normal webcam. Everything runs locally on your computer.

<img src="demo-gif.gif" width="500" alt="ASCII virtual camera demo">

## Requirements

- Python 3.10 to 3.12 recommended (some packages may not support the very newest Python yet)
- A webcam
- [OBS Studio](https://obsproject.com) installed, for its virtual camera driver (on macOS 13 or later, OBS 30 or later)

| System | Virtual camera |
|---|---|
| macOS | [OBS Studio](https://obsproject.com) (on macOS 13 or later, OBS 30 or later) |
| Windows | [OBS Studio](https://obsproject.com), or Unity Capture |
| Linux | v4l2loopback |
 
The Python code is the same on every system: `pyvirtualcam` finds whichever virtual camera is installed.
 
## Setup
 
### macOS
 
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
 
**3. Install the OBS virtual camera (one time only)**
 
1. Install OBS and move it into the **Applications** folder.
2. Open OBS and click **Start Virtual Camera**.
3. If macOS blocks it, allow it in **System Settings → General → Login Items & Extensions → Camera Extensions**, then restart OBS.
4. Click **Stop Virtual Camera** and quit OBS.
 
### Windows
 
**1. Create a virtual environment and install the packages** (in Command Prompt or PowerShell)
 
```bash
python -m venv .venv
.venv\Scripts\activate
pip install opencv-python numpy onnxruntime pyvirtualcam
```
 
**2. Download the RVM model** into the project folder
 
```bash
curl -L -O https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx
```
 
Or download it in your browser from the link above and move it into the project folder.
 
**3. Install a virtual camera**
 
Install [OBS Studio](https://obsproject.com). Its virtual camera is included, and no extra steps are needed. Alternatively, install **Unity Capture** if you don't want OBS.
 
### Linux
 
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
 
**3. Create a virtual camera with v4l2loopback** (example for Ubuntu)
 
```bash
sudo apt install v4l2loopback-dkms
sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="ASCII Camera"
```
 
The `modprobe` command creates the virtual camera and needs to be run again after each restart. `exclusive_caps=1` helps browsers such as Chrome detect it.
 
## Usage
 
Activate the environment and start the program:
 
```bash
# macOS and Linux
source .venv/bin/activate
python camera.py
 
# Windows
.venv\Scripts\activate
python camera.py
```
 
Then choose the virtual camera in your video app: **OBS Virtual Camera** on macOS and Windows (or **Unity Video Capture** with Unity Capture), or **ASCII Camera** on Linux. Press **q** in the preview window to quit.
 
On macOS, the first time, the system asks for camera permission for the app running Python (Terminal or VS Code). If the camera doesn't open, allow it in **System Settings → Privacy & Security → Camera** and restart that app.


## How it works

Every frame goes through these steps:

1. **Capture:** grab a frame from the webcam (1280 × 720) and mirror it.
2. **Find the person:** shrink the frame to 640 × 360 and run **Robust Video Matting**. The model returns an **alpha mask**: for every pixel, how much of it belongs to the person, from 0 to 1.
3. **Shrink to the character grid:** the frame and the mask are both shrunk to one pixel per character (160 × 45), averaging each block.
4. **Decide which cells are "person":** a cell turns on above 0.6 and off below 0.4, and keeps its previous state in between, so the outline doesn't flicker.
5. **Pick characters:** each cell's brightness (averaged over time to reduce jitter) chooses a character from a dark-to-bright ramp. Background cells get a blank.
6. **Build the image:** each character was drawn once at startup as a small image tile. NumPy picks the right tile for every cell at once and stitches them into one 1280 × 720 image.
7. **Send:** the image goes to the virtual camera and the preview window.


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

## Credits

- [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) by Shanchuan Lin et al., from the paper *Robust High-Resolution Video Matting with Temporal Guidance*.
- [OpenCV](https://opencv.org), [NumPy](https://numpy.org), [ONNX Runtime](https://onnxruntime.ai) and [pyvirtualcam](https://github.com/letmaik/pyvirtualcam)

## Privacy

All processing happens locally. No video is recorded, stored or uploaded by this program.
