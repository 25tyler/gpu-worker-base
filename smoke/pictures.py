"""pictures.py <in dir> <out dir>: each .jpg as it is, mirrored, and at half size."""
import glob, os, shutil, sys, cv2
src, out = sys.argv[1:]; os.makedirs(out, exist_ok=True)
for p in sorted(glob.glob(f"{src}/*.jpg")):
    n, im = os.path.basename(p)[:-4], cv2.imread(p)
    shutil.copy(p, f"{out}/{n}.jpg")
    cv2.imwrite(f"{out}/{n}-mirror.jpg", im[:, ::-1]); cv2.imwrite(f"{out}/{n}-half.jpg", cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
