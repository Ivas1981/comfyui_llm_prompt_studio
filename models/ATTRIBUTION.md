# Bundled model weights

These files are shipped for convenience so Face Detailer / Hires Fix work without a manual
download. They are **not** covered by the repository's source-code license; each weight keeps
the license and attribution of its upstream project. Verify the upstream terms before
redistributing this pack or using the weights commercially.

| File | Upstream / family | Notes |
| --- | --- | --- |
| `ultralytics/bbox/face_yolov8s.pt`, `face_yolov8m.pt` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | YOLOv8 face detectors. |
| `ultralytics/bbox/yolov8n-face.pt`, `yolov10*-face.pt`, `yolov11*-face.pt`, `yolov12*-face.pt` | Ultralytics-format community face models | Ultralytics training/inference code is AGPL-3.0; check each weight card. |
| `ultralytics/bbox/yolo26_face.pt` | [poptoz/yolo26_face.pt](https://huggingface.co/poptoz/yolo26_face.pt) | YOLO26 face detector. |
| `ultralytics/seg/face_yolov8n-seg2_60.pt`, `face_yolov8m-seg_60.pt` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | Face segmentation masks. |
| `ultralytics/seg/hair_yolov8n-seg_60.pt`, `skin_yolov8m-seg_400.pt` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | Hair / skin segmentation. |
| `ultralytics/gender/Gender.pt` | Community gender classifier | Source/license was not recorded when the file was added; verify before redistribution. |
| `upscale_models/sd15_resizer.pt`, `sdxl_resizer.pt` | ttl-nn latent resizers | Used by `hires_upscale_type=latent (model)`. |

`ultralytics` itself is an **optional** Python dependency (`pip install ".[face]"`) and is
licensed separately by its authors.
