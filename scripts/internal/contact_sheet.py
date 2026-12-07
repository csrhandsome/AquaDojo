"""Make a stacked contact sheet from several mp4 files: rows=videos, cols=frame indices."""
import sys
import imageio.v2 as io, numpy as np
from PIL import Image
out, idx, *vids = sys.argv[1:]
idx = [int(i) for i in idx.split(',')]
rows = []
for p in vids:
    r = io.get_reader(p)
    rows.append(np.concatenate([np.array(Image.fromarray(r.get_data(i)).resize((480, 270))) for i in idx], 1))
Image.fromarray(np.concatenate(rows, 0)).save(out)
