import cv2
import numpy as np
import onnxruntime as ort
import pyvirtualcam



COLS = 160
RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/*tfjrxnuvczmwqpdbkhaoXYUJCLQ0OZ#MW&8%B@$"
CELL_W, CELL_H = 8, 16        # size of one char in the output image, in pixels
GREEN = (178, 255, 124)

# person detection (Robust Video Matting)
MODEL_W, MODEL_H = 640, 360   # size the frame is shrunk to before the model sees it 
DOWNSAMPLE = 0.75             # the model works internally at 640 × 0.75 = 480 px wide (aim: 256 to 512)

# flicker settings 
BRIGHT_KEEP = 0.4             # how much of last frame's brightness to keep
ON, OFF = 0.6, 0.4            # a cell turns ON above ON, OFF below OFF, otherwise stays as it was


# ---------- draw each character ONCE, as a small image ("tile") ----------
# tiles[i] is a CELL_H × CELL_W picture of the character RAMP[i]
tiles = np.zeros((len(RAMP), CELL_H, CELL_W, 3), dtype=np.uint8)
for i, ch in enumerate(RAMP):                  # i = position, ch = character
    cv2.putText(tiles[i], ch, (0, CELL_H - 4),
        cv2.FONT_HERSHEY_PLAIN, 0.8, GREEN, 1)


# ---------- load the Robust Video Matting model ----------
session = ort.InferenceSession("rvm_mobilenetv3_fp32.onnx", providers=["CPUExecutionProvider"])

# the model's MEMORY: four "recurrent states", passed from one frame to the next.
# At the start they're tiny arrays of zeros ("no memory yet").
rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]
downsample = np.array([DOWNSAMPLE], dtype=np.float32)



cam = cv2.VideoCapture(0)            # 0 = the first camera
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720) #asks camera for 1280 × 720 frames instead of full HD, which means less work

if not cam.isOpened():
    print("Could not open the camera. Check the camera permission in System Settings.")
    exit()

# remembered between frames, for smoothing
prev_keep = None       # last frame's decision: which cells are "person"
smooth_bright = None   # the brightness, averaged over time
cv2.namedWindow("ascii", cv2.WINDOW_AUTOSIZE)


with pyvirtualcam.Camera(width=1280, height=720, fps=30, fmt=pyvirtualcam.PixelFormat.BGR) as vcam:
    print("Virtual camera:", vcam.device)

    while True:
        ok, frame = cam.read()           # grab one frame from webcam, ok records if it was successful
        if not ok:
            break
        frame = cv2.flip(frame, 1)       # mirror horizontally
        h, w = frame.shape[:2]


        # ---------- find the person with RVM ----------
        small_in = cv2.resize(frame, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small_in, cv2.COLOR_BGR2RGB)                 # the model wants RGB
        src = rgb.astype(np.float32) / 255.0                             # 0 to 1 instead of 0 to 255
        src = src.transpose(2, 0, 1)[np.newaxis]                         # (H, W, 3) → (1, 3, H, W)

        fgr, pha, *rec = session.run(None, {
            "src": src,
            "r1i": rec[0], "r2i": rec[1], "r3i": rec[2], "r4i": rec[3],   # last frame's memory
            "downsample_ratio": downsample,
        })
        person = pha[0, 0]               # (MODEL_H, MODEL_W): 0 = background, 1 = person


        # shrink to one pixel per character
        rows = int(COLS * h / w * (CELL_W / CELL_H))   # how many rows of characters fit, keeping the shape
        small = cv2.resize(frame, (COLS, rows), interpolation=cv2.INTER_AREA)
        person_small = cv2.resize(person, (COLS, rows), interpolation=cv2.INTER_AREA)

        #turn colour into brightness (0 to 255)
        brightness = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # two thresholds: ON above ON, OFF below OFF, otherwise stays as last frame
        on = person_small >= ON
        off = person_small < OFF
        if prev_keep is None:
            keep = on
        else:
            keep = np.where(on, True, np.where(off, False, prev_keep))
        prev_keep = keep

        # average the brightness over time, so the characters don't jitter
        if smooth_bright is None:
            smooth_bright = brightness.astype(np.float32)
        else:
            smooth_bright = BRIGHT_KEEP * smooth_bright + (1 - BRIGHT_KEEP) * brightness

        # for EVERY cell at once: which character (pos in RAMP) it gets
        idx = smooth_bright.astype(np.int32) * (len(RAMP) - 1) // 255
        idx[~keep] = 0                                            # background cells get tile 0 (blank)

        # pick the matching tile for every cell, combine them into one image
        grid = tiles[idx]                                         # shape: (rows, COLS, CELL_H, CELL_W, 3)
        ascii_img = grid.transpose(0, 2, 1, 3, 4).reshape(rows * CELL_H, COLS * CELL_W, 3)


        cv2.imshow("ascii", ascii_img)   # show the ASCII image instead of the camera
        
        if ascii_img.shape[:2] != (720, 1280):                 # not exactly 720 tall × 1280 wide? (maybe webcam is different shape)
            ascii_img = cv2.resize(ascii_img, (1280, 720))
        vcam.send(ascii_img)             # send the frame to the virtual camera
        vcam.sleep_until_next_frame()


        if cv2.waitKey(1) & 0xFF == ord("q"):   # press q to quit
            break

cam.release()
cv2.destroyAllWindows()