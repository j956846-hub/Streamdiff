import re
path = '/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/vtransforms/depth_lss.py'
with open(path, 'r') as f:
    text = f.read()
text = text.replace('nn.Conv2d(1, 8, 1)', 'nn.Conv2d(6, 8, 1)')
with open(path, 'w') as f:
    f.write(text)
