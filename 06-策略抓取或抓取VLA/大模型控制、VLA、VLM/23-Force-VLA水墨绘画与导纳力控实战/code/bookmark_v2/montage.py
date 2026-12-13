import sys
import cv2, numpy as np
from elements import render, OUT
combos = sys.argv[1].split(",")
seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0] * len(combos)
name = sys.argv[3] if len(sys.argv) > 3 else "montage"
ims = []
for q, sd in zip(combos, seeds):
    cv = render(q, sd)
    im = cv2.resize(np.clip(cv.img * 255, 0, 255).astype(np.uint8)[..., ::-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    im = cv2.copyMakeBorder(im, 40, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(im, f"{q} s{sd} {len(cv.strokes)}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    ims.append(im)
cv2.imwrite(str(OUT / f"{name}.png"), np.hstack(ims))
