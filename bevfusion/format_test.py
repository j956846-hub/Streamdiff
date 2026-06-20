import re
with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'r') as f:
    text = f.read()

old_logic = """        import builtins
        builtins.print(f"forward_test res type: {type(res)}, len: {len(res) if isinstance(res, (list, tuple)) else 'N/A'}")
        if isinstance(res, (list, tuple)) and len(res) > 0:
             builtins.print(f"forward_test res[0] type: {type(res[0])}, form: {type(res[0][0]) if isinstance(res[0], (list, tuple)) and len(res[0])>0 else 'N/A'}")
        
        bboxes = super().get_bboxes(res, metas)"""

new_logic = """        # TransFusionHead expects res format: tuple(list[dict])
        # Which structurally is usually ([{...}], ) where ... is predictions per layer
        if isinstance(res, list) and isinstance(res[0], dict):
            # It's currently a list of a single dict
            res = ([res],)

        bboxes = super().get_bboxes(res, metas)"""

text = text.replace(old_logic, new_logic)

with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'w') as f:
    f.write(text)
