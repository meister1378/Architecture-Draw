# Architecture-Draw

Source code for the paper-style architecture figures in my model repositories. Each figure is drawn in
matplotlib from code (no drawing tool), with a shared style: serif type, draw.io pastel palette, soft shadows.

| Folder | Figure for |
|---|---|
| [CodeNet](CodeNet) | [CodeNet](https://github.com/meister1378/CodeNet): calibration-free crowd localization and metric BEV |
| [UPFN](UPFN) | [UPFN](https://github.com/meister1378/UPFN) |
| [NePFNet](NePFNet) | [NePFNet](https://github.com/meister1378/NePFNet): NePFNet (`draw.py`) and NePFNet-RT (`draw_rt.py`) |
| [BiaSRNet](BiaSRNet) | [BiaSRNet](https://github.com/meister1378/BiaSRNet) |
| [BiadSRNet](BiadSRNet) | [BiadSRNet](https://github.com/meister1378/BiadSRNet) |
| [TurbIR](TurbIR) | [TurbIR](https://github.com/meister1378/TurbIR) |
| [PAFuNet](PAFuNet) | [PAFuNet](https://github.com/meister1378/PAFuNet) |

![CodeNet](CodeNet/architecture.png)

## Usage

```bash
pip install matplotlib numpy opencv-python
python CodeNet/draw.py        # -> CodeNet/architecture.png + .pdf
python UPFN/draw.py           # same for every folder
```

- `paperfig.py`: shared palette and primitives (`canvas`, `shadow_box`, `trapezoid`, `token`, `arrow`, `img`, `save`, ...).
  The UPFN / NePFNet / BiaSRNet / BiadSRNet / TurbIR / PAFuNet scripts use it. The CodeNet script is standalone.
- Each folder holds the images its figure embeds (`img/`, `inputs/`, `prompts/`) and the rendered `architecture.png` / `.pdf`.
- Font: Liberation Serif (`fonts-liberation`). Other fonts work, but spacing changes.
  With it, every script reproduces the figure in its model repository exactly.
