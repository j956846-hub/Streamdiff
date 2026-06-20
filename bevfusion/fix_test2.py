import re
with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'r') as f:
    text = f.read()

old_logic = """        assert len(res) == 1, "only support one level features."
        res = res[0]
        bboxes = super().get_bboxes(res, metas)"""

new_logic = """        assert len(res) == 1, "only support one level features."
        bboxes = super().get_bboxes(res, metas)"""

text = text.replace(old_logic, new_logic)

with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'w') as f:
    f.write(text)
