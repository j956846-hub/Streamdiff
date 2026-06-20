import re
with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'r') as f:
    text = f.read()

old_logic = "    def forward_single(self, inputs, img_inputs, metas, temporal_prior_boxes=None):\n        batch_size = inputs.shape[0]"
new_logic = """    def forward_single(self, inputs, img_inputs, metas, temporal_prior_boxes=None):
        if isinstance(inputs, list):
            inputs = inputs[0]
        if isinstance(img_inputs, list) and len(img_inputs) > 0 and img_inputs[0] is None:
            img_inputs = None
        batch_size = inputs.shape[0]"""

text = text.replace(old_logic, new_logic)

with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'w') as f:
    f.write(text)
