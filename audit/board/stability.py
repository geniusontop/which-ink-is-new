"""Estimate stationary board motion in raw 1024x576 board frames. Usage: path.mp4 [first last]."""
import sys
import cv2
import numpy as np

POINTS = [(172,90),(370,85),(481,110),(591,198),(919,205),(642,90),(498,20)]

def peak(x):
    if len(x) != 3:
        return 0.
    return 0.5 * (x[0] - x[2]) / (x[0] + x[2] - 2*x[1] + 1e-9)

def estimate(path, first=30, last=219):
    if not 0 <= first < last:
        raise ValueError("Expected a nonempty frame range")
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    ref = []
    drift = []
    counts = []
    for i in range(last+1):
        ok, im = cap.read()
        if not ok or im.shape[:2] != (576,1024):
            raise ValueError(f"Frame {i} missing or incorrect dimensions")
        if i < first:
            continue
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)
        high = gray - cv2.GaussianBlur(gray,(9,9),1.6)
        shifts = []
        for j,(x,y) in enumerate(POINTS):
            area = high[y-19:y+20,x-19:x+20]
            if i == first:
                ref.append(area[4:-4,4:-4].copy())
            cc = cv2.matchTemplate(area,ref[j],cv2.TM_CCOEFF_NORMED)
            v,u = np.unravel_index(cc.argmax(),cc.shape)
            if cc[v,u] > .5:
                shifts.append((u-4+peak(cc[v,u-1:u+2]),v-4+peak(cc[v-1:v+2,u])))
        if len(shifts) < 3:
            raise ValueError(f"Not enough stationary features in frame {i}")
        counts.append(len(shifts))
        drift.append(np.median(shifts,axis=0))
    cap.release()
    print("Accepted patch count range", min(counts),max(counts))
    print(f"Input pixel displacement at frames {first} through {last} relative to frame {first} (median, P95, max)",
          np.quantile(np.linalg.norm(drift,axis=1),[.5,.95,1.]))

if __name__ == "__main__":
    cv2.setNumThreads(1)
    estimate(sys.argv[1], *map(int,sys.argv[2:]))
