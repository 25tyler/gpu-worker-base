#!/bin/bash
# The worker's face blur packages and Gyroflow inside the built image, on the runner's processor (no GPU): every model
# file loads in the same classes the worker uses, and Gyroflow's Linux build runs headless and renders a test clip.
# Models and Gyroflow come from their publishers here, as cloud/push_models.py sends them to the worker bundle.
set -eux
cd /tmp
M=/tmp/models; mkdir -p $M/uniface $M/mediapipe $M/rtmlib
curl -sfL -o $M/uniface/scrfd_10g.onnx https://github.com/yakhyo/uniface/releases/download/weights/scrfd_10g_kps.onnx
curl -sfL -o $M/mediapipe/selfie_multiclass_256x256.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
for z in rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122; do
  curl -sfL -o /tmp/m.zip https://download.openmmlab.com/mmpose/v1/projects/$z.zip
  python -c "import zipfile,sys; z=zipfile.ZipFile('/tmp/m.zip'); open(sys.argv[1],'wb').write(z.read(next(n for n in z.namelist() if n.endswith('end2end.onnx'))))" $M/rtmlib/$(basename $z).onnx
done
sha256sum $M/*/*
UNIFACE_CACHE_DIR=$M/uniface python - <<'PY'
import numpy as np, onnxruntime as o
print("onnxruntime", o.__version__, o.get_available_providers())
from uniface.constants import SCRFDWeights
from uniface.detection import SCRFD
from rtmlib import RTMPose, YOLOX
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
import mediapipe as mp
M = "/tmp/models"
img = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
print("scrfd faces", len(SCRFD(model_name=SCRFDWeights.SCRFD_10G_KPS, providers=["CPUExecutionProvider"]).detect(img)))
people = YOLOX(f"{M}/rtmlib/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx", model_input_size=(640, 640), backend="onnxruntime", device="cpu")(img)
print("people", len(people))
pose = RTMPose(f"{M}/rtmlib/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx", model_input_size=(288, 384), backend="onnxruntime", device="cpu")
pts, sc = pose(img, bboxes=[[100, 100, 400, 600]])
print("rtmw points", pts.shape)
seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
    base_options=mpt.BaseOptions(model_asset_path=f"{M}/mediapipe/selfie_multiclass_256x256.tflite"), output_category_mask=True))
m = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=img)).category_mask.numpy_view()
print("segmenter mask", m.shape)
PY
curl -sfL -o gf.tgz https://github.com/gyroflow/gyroflow/releases/download/v1.7.1/Gyroflow-linux64.tar.gz
echo "d96cdcb28af02533b4cd9544522b56c76524d63ab697e0a6150693ba2f62dcf7  gf.tgz" | sha256sum -c
mkdir -p /opt/gyroflow && tar xzf gf.tgz -C /opt/gyroflow
GF=/opt/gyroflow/Gyroflow/gyroflow
echo "libraries not found:"; ldd $GF | grep "not found" || echo none
export QT_QPA_PLATFORM=offscreen
$GF --help | head -5
ffmpeg -v error -y -f lavfi -i testsrc2=size=1920x1080:rate=30 -t 3 -c:v libx264 -pix_fmt yuv420p /tmp/clip.mp4
set +e
$GF /tmp/clip.mp4 /s/lens-sim-190.json --ignore-file-motion --optical-per-frame -f \
  --preset "{ 'version': 2, 'stabilization': { 'fov': 1.0, 'adaptive_zoom_window': 0.0, 'output_projection': 'rectilinear', 'lens_correction_amount': 1.0, 'method': 'Plain 3D', 'smoothing_params': [{'name':'time_constant','value':10.0}] } }" \
  -p "{ 'codec': 'H.264/AVC', 'bitrate': 20, 'audio': false, 'output_path': '/tmp/out.mp4' }" > /tmp/gf.log 2>&1
rc=$?; set -e
tail -30 /tmp/gf.log
echo "gyroflow exit $rc"; ls -la /tmp/out.mp4
ffprobe -v error -count_frames -select_streams v -show_entries stream=nb_read_frames,width,height -of csv=p=0 /tmp/out.mp4
