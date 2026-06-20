import re
with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'r') as f:
    text = f.read()

old_logic = """        assert len(res) == 1, "only support one level features."
        bboxes = super().get_bboxes(res, metas)"""

new_logic = """        assert len(res) == 1, "only support one level features."
        res = res[0]
        # In BEVFusion, get_bboxes expects res to be a list of lists of dicts
        # BUT transfusion expects res to be tuple of lists... Wait! If we pass [res] instead of res that might fix it.
        # Let's print out what res is.
        import builtins
        builtins.print(f"forward_test res type: {type(res)}, len: {len(res) if isinstance(res, (list, tuple)) else 'N/A'}")
        if isinstance(res, (list, tuple)) and len(res) > 0:
             builtins.print(f"forward_test res[0] type: {type(res[0])}, form: {type(res[0][0]) if isinstance(res[0], (list, tuple)) and len(res[0])>0 else 'N/A'}")
        
        bboxes = super().get_bboxes(res, metas)"""

text = text.replace(old_logic, new_logic)

with open('/allData/data1/y25208073/projects/StreamDiff/bevfusion/mmdet3d/models/heads/bbox/stream_diffusion.py', 'w') as f:
    f.write(text)
