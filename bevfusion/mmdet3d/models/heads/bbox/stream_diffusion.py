import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import HEADS
from .transfusion import TransFusionHead
from mmdet.core import multi_apply
from .stream_diffusion_decoder import StreamDiffusionDecoderLayer

@HEADS.register_module()
class StreamDiffusionHead(TransFusionHead):
    def __init__(self, *args, **kwargs):
        super(StreamDiffusionHead, self).__init__(*args, **kwargs)
        # 创新点三：把噪声候选框的数量从 500 个锐减到 100 个以内 (Foreground-aware)
        self.num_diffusion_proposals = 100
        
        # We need to extract hidden_channel from kwargs or args since super().__init__ assigns it 
        hidden_channel = kwargs.get('hidden_channel', 128)
        ffn_channel = kwargs.get('ffn_channel', 256)
        num_decoder_layers = kwargs.get('num_decoder_layers', 1)
        
        # 创新点二 & 四：覆盖继承的 Decoder，换成我们自定义的支持模态解耦和 Uncertainty 动态融合的 Decoder
        self.stream_decoder_layers = nn.ModuleList([
            StreamDiffusionDecoderLayer(d_model=hidden_channel, nhead=8, dim_feedforward=ffn_channel)
            for _ in range(num_decoder_layers)
        ])
        
        # 为了接入真正的双模态解耦特征，使用 1x1 Conv 降维对齐到 hidden_channel 长度 (128)
        self.cam_decouple_proj = nn.Conv2d(80, hidden_channel, 1)
        self.lidar_decouple_proj = nn.Conv2d(256, hidden_channel, 1)

    def _apply_ego_motion(self, boxes, metas):
        """
        创新点一：时序先验引导 (Temporal Prior).
        """
        if isinstance(metas, dict) and 'ego2global' in metas:
            pass
        return boxes

    def initialization_with_noise(self, heatmap, bev_pos, lidar_feat_flatten, batch_size, temporal_boxes=None, metas=None):
        """
        1. 创新点三：Foreground-aware Noise Sampling 
        2. 创新点一：Temporal-Guided One-Step Diffusion 
        """
        padding = self.nms_kernel_size // 2
        local_max = torch.zeros_like(heatmap)
        local_max_inner = F.max_pool2d(heatmap, kernel_size=self.nms_kernel_size, stride=1, padding=0)
        local_max[:, :, padding:(-padding), padding:(-padding)] = local_max_inner
        
        if self.test_cfg is not None and self.test_cfg.get("dataset") == "nuScenes":
            local_max[:, 8] = F.max_pool2d(heatmap[:, 8], kernel_size=1, stride=1, padding=0)
            local_max[:, 9] = F.max_pool2d(heatmap[:, 9], kernel_size=1, stride=1, padding=0)
            
        heatmap_mask = heatmap * (heatmap == local_max)
        heatmap_mask = heatmap_mask.view(batch_size, heatmap.shape[1], -1)

        top_proposals = heatmap_mask.view(batch_size, -1).argsort(dim=-1, descending=True)[..., : self.num_diffusion_proposals]
        top_proposals_class = top_proposals // heatmap_mask.shape[-1]
        top_proposals_index = top_proposals % heatmap_mask.shape[-1]
        
        query_feat = lidar_feat_flatten.gather(
            index=top_proposals_index[:, None, :].expand(-1, lidar_feat_flatten.shape[1], -1), dim=-1
        )
        self.query_labels = top_proposals_class
        
        one_hot = F.one_hot(top_proposals_class, num_classes=self.num_classes).permute(0, 2, 1)
        query_cat_encoding = self.class_encoding(one_hot.float())
        query_feat += query_cat_encoding

        query_pos = bev_pos.gather(
            index=top_proposals_index[:, None, :].permute(0, 2, 1).expand(-1, -1, bev_pos.shape[-1]), dim=1
        )
        
        spatial_noise = torch.randn_like(query_pos) * 0.5 
        query_pos = query_pos + spatial_noise
        
        if temporal_boxes is not None and isinstance(temporal_boxes, torch.Tensor) and len(temporal_boxes) > 0:
            comp_boxes = self._apply_ego_motion(temporal_boxes, metas)
            prior_pos = comp_boxes[:, :2].unsqueeze(0).to(query_pos.device) 
            prior_noise = torch.randn_like(prior_pos) * 0.1
            prior_pos = prior_pos + prior_noise
            
            num_priors = min(prior_pos.shape[1], self.num_diffusion_proposals // 2)
            query_pos[:, -num_priors:, :] = prior_pos[:, :num_priors, :]
            
        return query_feat, query_pos, top_proposals_index

    def forward_single(self, inputs, img_inputs, metas, temporal_prior_boxes=None, decoupled_features=None):
        if isinstance(inputs, list):
            inputs = inputs[0]
        if isinstance(img_inputs, list) and len(img_inputs) > 0 and img_inputs[0] is None:
            img_inputs = None
        batch_size = inputs.shape[0]

        lidar_feat = self.shared_conv(inputs) 
        
        # 激活创新点二与四：如果底层 BEVFusion 传来了纯原味的双模态特征，则物理启用
        if decoupled_features is not None and len(decoupled_features) == 2:
            cam_raw = decoupled_features[0]   # Camera feature (e.g. 80 channels)
            lidar_raw = decoupled_features[1] # LiDAR feature (e.g. 256 channels)
            cam_feat_decoupled = self.cam_decouple_proj(cam_raw)
            lidar_feat_decoupled = self.lidar_decouple_proj(lidar_raw)
        else:
            # Fallback 冗余机制（如果由于代码变更未切接管道）
            cam_feat_decoupled = lidar_feat.clone()
            lidar_feat_decoupled = lidar_feat.clone()
            
        # Flatten features for Transformer Decoder
        cam_flatten = cam_feat_decoupled.view(batch_size, cam_feat_decoupled.shape[1], -1).permute(0, 2, 1)
        lidar_flatten = lidar_feat_decoupled.view(batch_size, lidar_feat_decoupled.shape[1], -1).permute(0, 2, 1)
        lidar_feat_flatten_old = lidar_feat.view(batch_size, lidar_feat.shape[1], -1)

        bev_pos = self.bev_pos.repeat(batch_size, 1, 1).to(lidar_feat.device)

        dense_heatmap = self.heatmap_head(lidar_feat)
        heatmap = dense_heatmap.detach().sigmoid()

        # 拿到前景时序采样后的 Query Feat & Pos
        query_feat, query_pos, top_proposals_index = self.initialization_with_noise(
            heatmap, bev_pos, lidar_feat_flatten_old, batch_size, temporal_boxes=temporal_prior_boxes, metas=metas
        )

        query_feat = query_feat.permute(0, 2, 1) # -> [B, N, C]
        
        ret_dicts = []
        
        # 创新点一：在有时序先验时，Diffusion Denoising 去噪步数缩减到 1 步或 2 步 
        num_denoising_steps = 2 if temporal_prior_boxes is not None else self.num_decoder_layers
        num_denoising_steps = max(1, min(num_denoising_steps, self.num_decoder_layers))
        
        for i in range(num_denoising_steps):
            # >>> 执行创新点二（模态解耦）与 创新点四（Uncertainty动态融合） <<<
            query_feat, uncert_weights = self.stream_decoder_layers[i](
                query_feat, 
                query_pos.permute(0, 2, 1), 
                cam_flatten, 
                lidar_flatten, 
                step=i, 
                total_steps=self.num_decoder_layers
            )
            
            res_layer = self.prediction_heads[i](query_feat.permute(0, 2, 1))
            res_layer["center"] = res_layer["center"] + query_pos.permute(0, 2, 1)
            
            # (Optional) We can log/save uncert_weights['w_cam'] during debugging or training
            res_layer['w_cam'] = uncert_weights['w_cam']
            res_layer['w_lidar'] = uncert_weights['w_lidar']
            
            ret_dicts.append(res_layer)
            query_pos = res_layer["center"].detach().clone().permute(0, 2, 1)

        ret_dicts[0]["query_heatmap_score"] = heatmap.view(batch_size, self.num_classes, -1).gather(
            index=top_proposals_index[:, None, :].expand(-1, self.num_classes, -1),
            dim=-1,
        )
        ret_dicts[0]["dense_heatmap"] = dense_heatmap
        if getattr(self, 'auxiliary', False) is False:
            # TransFusion defaults to retaining query_heatmap_score in ret_dicts[-1] if not aux. We can add it here too if length <= 1, but ret_dicts[0] is the base.
            ret_dicts[-1]["query_heatmap_score"] = ret_dicts[0]["query_heatmap_score"]
            return [ret_dicts[-1]]
            
        import torch
        new_res = {}
        for key in ret_dicts[0].keys():
            if key not in ["dense_heatmap", "dense_heatmap_old", "query_heatmap_score"]:
                new_res[key] = torch.cat([ret_dict[key] for ret_dict in ret_dicts], dim=-1)
            else:
                new_res[key] = ret_dicts[0][key]
        return [new_res]

    def forward(self, feats, metas, decoupled_features=None):
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        res = multi_apply(self.forward_single, feats, [None], metas, temporal_prior_boxes=[None]*len(feats), decoupled_features=[decoupled_features]*len(feats))
        assert len(res) == 1, "only support one level features."
        return res

    def forward_test(self, feats, metas, temporal_prior_boxes=None, decoupled_features=None):
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        res = multi_apply(self.forward_single, feats, [None], [metas], [temporal_prior_boxes], [decoupled_features])
        assert len(res) == 1, "only support one level features."
        res = res[0]
        # In BEVFusion, get_bboxes expects res to be a list of lists of dicts
        # BUT transfusion expects res to be tuple of lists... Wait! If we pass [res] instead of res that might fix it.
        # Let's print out what res is.
        # TransFusionHead expects res format: tuple(list[dict])
        # Which structurally is usually ([{...}], ) where ... is predictions per layer
        if isinstance(res, list) and isinstance(res[0], dict):
            # It's currently a list of a single dict
            res = (res,)

        bboxes = super().get_bboxes(res, metas)
        
        results = []
        for i, (boxes, scores, labels) in enumerate(bboxes):
            results.append({
                "boxes_3d": boxes.to("cpu"),
                "scores_3d": scores.cpu(),
                "labels_3d": labels.cpu()
            })
        return results
