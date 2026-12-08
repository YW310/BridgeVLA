'''
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/mvt/mvt.py
Therefore, the code is also under the NVIDIA Source Code License

Author: Peiyan Li
Email: peiyan.li@cripac.ia.ac.cn
'''
import copy
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from torch import nn
import bridgevla.mvt.utils as mvt_utils
from bridgevla.mvt.mvt_single import MVT as MVTSingle
from bridgevla.mvt.config import get_cfg_defaults
from bridgevla.models.oracle_prior import (
    InternalObjectSlotPredictor,
    InternalRoleQueryPredictor,
    OraclePriorFeatureAdapter,
    OracleRelationAnchorFeatureAdapter,
    OracleRelationGatedFeatureAdapter,
    rasterize_instance_points,
)
from bridgevla.models.cross_scale_roles import inherit_coarse_roles
from bridgevla.models.refine_role_masks import RoleConditionedRefineMaskHead
from bridgevla.models.role_separation import visible_role_support
from bridgevla.models.heatmap_transport import reproject_role_heatmaps

class MVT(nn.Module):
    def __init__(
        self,
        depth,
        img_size,
        img_feat_dim,
        feat_dim,
        im_channels,
        activation,
        decoder_dropout,
        img_patch_size,
        final_dim,
        self_cross_ver,
        add_corr,
        norm_corr,
        add_pixel_loc,
        add_depth,
        rend_three_views,
        use_point_renderer,
        pe_fix,
        feat_ver,
        wpt_img_aug,
        inp_pre_pro,
        inp_pre_con,
        cvx_up,
        xops,
        rot_ver,
        num_rot,
        stage_two,
        st_sca,
        st_wpt_loc_aug,
        st_wpt_loc_inp_no_noise,
        img_aug_2,
        renderer_device,
        load_pretrain=False,
        pretrain_path=None,
        flash_attention_2=False,
        backbone_type='paligemma',
        backbone_model_id='',
        backbone_num_layers=0,
        oracle_prior_adapter_rank=0,
        oracle_prior_relation=False,
        oracle_relation_gated_adapter=False,
        oracle_adapter_translation_only=False,
        oracle_relation_anchor_rank=0,
        object_slots_enabled=False,
        object_slot_predictor_type='slots',
        object_slot_num_slots=6,
        object_slot_dim=128,
        object_slot_decoder_layers=2,
        object_slot_num_heads=4,
        object_slot_point_samples=128,
        object_slot_confidence_threshold=0.25,
        object_conditioning_shared_action_features=False,
        object_conditioning_use_context=False,
        object_conditioning_supervise_mixed_role_maps=False,
        object_conditioning_inherit_coarse_roles=False,
        object_conditioning_preserve_role_tokens=False,
        object_conditioning_refine_role_masks=False,
        object_conditioning_refine_local_query=False,
        object_conditioning_refine_heatmap_residual=False,
        object_conditioning_refine_relocalize=False,
        object_conditioning_refine_hint_dropout=0.,
        object_conditioning_soft_coarse_queries=False,
        object_conditioning_soft_coarse_null_renorm=False,
        object_conditioning_refine_mask_detach=False,
        backbone_assets_id='',
    ):
        super().__init__()
        if not 0 <= object_conditioning_refine_hint_dropout <= 1 or (
            object_conditioning_refine_hint_dropout and not object_conditioning_refine_relocalize
        ):
            raise ValueError('refine_hint_dropout requires relocalize and a probability in [0,1]')
        if object_conditioning_refine_relocalize and not (
            object_conditioning_refine_role_masks and object_conditioning_refine_local_query
            and object_slot_predictor_type == 'role_queries' and not object_conditioning_refine_heatmap_residual
        ):
            raise ValueError('refine_relocalize requires role_queries, local mask/query heads and no heatmap residual')
        if object_conditioning_soft_coarse_null_renorm and not object_conditioning_soft_coarse_queries:
            raise ValueError('soft_coarse_null_renorm requires soft_coarse_queries=True')
        if object_conditioning_soft_coarse_queries:
            if not object_slots_enabled or object_slot_predictor_type != 'slots' or not stage_two:
                raise ValueError('soft_coarse_queries requires independent unordered slots and stage_two=True')
            if object_conditioning_inherit_coarse_roles or object_conditioning_refine_role_masks:
                raise ValueError('soft_coarse_queries conflicts with hard role inheritance/refine masks')
        if object_conditioning_refine_heatmap_residual and not (
            object_conditioning_refine_role_masks and object_slot_predictor_type == 'role_queries'
        ):
            raise ValueError('refine_heatmap_residual requires refine masks and role_queries')
        if object_conditioning_refine_local_query and not object_conditioning_refine_role_masks:
            raise ValueError('refine_local_query requires refine_role_masks')
        if object_conditioning_refine_role_masks and not (
            object_conditioning_inherit_coarse_roles and object_conditioning_preserve_role_tokens
        ):
            raise ValueError('refine_role_masks requires inherited roles and preserved tokens')
        if object_conditioning_refine_mask_detach and not object_conditioning_refine_role_masks:
            raise ValueError('refine_mask_detach requires refine_role_masks')
        if oracle_prior_adapter_rank < 0:
            raise ValueError('oracle_prior_adapter_rank must be >= 0')
        if oracle_relation_anchor_rank < 0:
            raise ValueError('oracle_relation_anchor_rank must be >= 0')
        if oracle_relation_gated_adapter and not oracle_prior_relation:
            raise ValueError(
                'oracle_relation_gated_adapter requires oracle_prior_relation'
            )
        if oracle_relation_gated_adapter and oracle_prior_adapter_rank <= 0:
            raise ValueError(
                'oracle_relation_gated_adapter requires adapter rank > 0'
            )
        if oracle_relation_anchor_rank > 0 and not oracle_prior_relation:
            raise ValueError(
                'oracle_relation_anchor_rank requires oracle_prior_relation'
            )
        if oracle_relation_anchor_rank > 0 and not oracle_relation_gated_adapter:
            raise ValueError(
                'oracle_relation_anchor_rank enhances the relation-gated adapter'
            )
        if oracle_relation_anchor_rank > 0 and oracle_prior_adapter_rank <= 0:
            raise ValueError(
                'oracle_relation_anchor_rank requires adapter rank > 0'
            )
        if object_slots_enabled and not oracle_prior_relation:
            raise ValueError('object slots require oracle_prior_relation=True')
        if object_slots_enabled and not oracle_relation_gated_adapter:
            raise ValueError('object slots require the relation-gated adapter')
        if object_slots_enabled and oracle_prior_adapter_rank <= 0:
            raise ValueError('object slots require adapter rank > 0')
        if object_conditioning_use_context and oracle_relation_anchor_rank <= 0:
            raise ValueError('object instruction context requires a relation-anchor adapter')
        if object_conditioning_shared_action_features and oracle_adapter_translation_only:
            raise ValueError('shared action features conflict with translation-only routing')
        if (object_conditioning_supervise_mixed_role_maps
                or object_conditioning_inherit_coarse_roles
                or object_conditioning_preserve_role_tokens) and not object_slots_enabled:
            raise ValueError('role feature switches require internal object slots')
        if object_conditioning_inherit_coarse_roles and not stage_two:
            raise ValueError('inherit_coarse_roles requires stage_two=True')
        if (object_conditioning_inherit_coarse_roles or object_conditioning_preserve_role_tokens):
            if not object_conditioning_shared_action_features or oracle_relation_anchor_rank <= 0:
                raise ValueError('role inheritance/preservation requires shared action features and an anchor')
        if object_conditioning_inherit_coarse_roles and not add_corr:
            raise ValueError('role inheritance requires rendered XYZ correlation channels')
        if object_slot_predictor_type not in ('slots', 'role_queries'):
            raise ValueError('object_slot_predictor_type must be slots or role_queries')
        if object_slot_predictor_type == 'role_queries':
            if not object_slots_enabled or object_slot_num_slots != 2:
                raise ValueError('role_queries requires enabled object slots and num_slots=2')
            if not object_conditioning_shared_action_features or oracle_relation_anchor_rank <= 0:
                raise ValueError('role_queries requires shared action features and an anchor')
            if object_conditioning_supervise_mixed_role_maps:
                raise ValueError('role_queries already supervises role maps; disable supervise_mixed_role_maps')
            if not add_corr:
                raise ValueError('role_queries requires rendered XYZ correlation channels')

        from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer

        global BoxRenderer

        # creating a dictonary of all the input parameters
        args = copy.deepcopy(locals())
        del args["self"]
        del args["__class__"]
        del args["stage_two"]
        del args["st_sca"]
        del args["st_wpt_loc_aug"]
        del args["st_wpt_loc_inp_no_noise"]
        del args["img_aug_2"]
        del args['oracle_prior_adapter_rank']
        del args['oracle_prior_relation']
        del args['oracle_relation_gated_adapter']
        del args['oracle_adapter_translation_only']
        del args['oracle_relation_anchor_rank']
        del args['object_slots_enabled']
        del args['object_slot_predictor_type']
        del args['object_slot_num_slots']
        del args['object_slot_dim']
        del args['object_slot_decoder_layers']
        del args['object_slot_num_heads']
        del args['object_slot_point_samples']
        del args['object_slot_confidence_threshold']
        del args['object_conditioning_shared_action_features']
        del args['object_conditioning_use_context']
        del args['object_conditioning_supervise_mixed_role_maps']
        del args['object_conditioning_inherit_coarse_roles']
        del args['object_conditioning_preserve_role_tokens']
        del args['object_conditioning_refine_role_masks']
        del args['object_conditioning_refine_local_query']
        del args['object_conditioning_refine_heatmap_residual']
        del args['object_conditioning_refine_relocalize']
        del args['object_conditioning_refine_hint_dropout']
        del args['object_conditioning_soft_coarse_queries']
        del args['object_conditioning_soft_coarse_null_renorm']
        del args['object_conditioning_refine_mask_detach']

        self.rot_ver = rot_ver
        self.num_rot = num_rot
        self.stage_two = stage_two
        self.st_sca = st_sca
        self.st_wpt_loc_aug = st_wpt_loc_aug
        self.st_wpt_loc_inp_no_noise = st_wpt_loc_inp_no_noise
        self.img_aug_2 = img_aug_2
        self.oracle_prior_relation = bool(oracle_prior_relation)
        self.oracle_relation_gated_adapter = bool(
            oracle_relation_gated_adapter
        )
        self.oracle_adapter_translation_only = bool(
            oracle_adapter_translation_only
        )
        self.oracle_relation_anchor_rank = int(oracle_relation_anchor_rank)
        self.object_slots_enabled = bool(object_slots_enabled)
        self.object_slot_predictor_type = object_slot_predictor_type
        self.object_conditioning_shared_action_features = bool(object_conditioning_shared_action_features)
        self.object_conditioning_use_context = bool(object_conditioning_use_context)
        self.object_conditioning_supervise_mixed_role_maps = bool(object_conditioning_supervise_mixed_role_maps)
        self.object_conditioning_inherit_coarse_roles = bool(object_conditioning_inherit_coarse_roles)
        self.object_conditioning_preserve_role_tokens = bool(object_conditioning_preserve_role_tokens)
        self.object_conditioning_refine_role_masks = bool(object_conditioning_refine_role_masks)
        self.object_conditioning_refine_local_query = bool(object_conditioning_refine_local_query)
        self.object_conditioning_refine_heatmap_residual = bool(object_conditioning_refine_heatmap_residual)
        self.object_conditioning_refine_relocalize = bool(object_conditioning_refine_relocalize)
        self.object_conditioning_soft_coarse_queries = bool(object_conditioning_soft_coarse_queries)
        self.object_conditioning_soft_coarse_null_renorm = bool(object_conditioning_soft_coarse_null_renorm)
        self.object_conditioning_refine_mask_detach = bool(object_conditioning_refine_mask_detach)
        oracle_prior_channels = 2 if oracle_prior_relation else 1
        # for verifying the input
        self.feat_ver = feat_ver
        self.img_feat_dim = img_feat_dim

        self.renderer = BoxRenderer(
            device=renderer_device,
            img_size=(img_size, img_size),
            three_views=rend_three_views,
            with_depth=add_depth,
        )
        self.num_img = self.renderer.num_img
        self.img_size = img_size
        self.mvt1 = MVTSingle(
            **args,
            renderer=self.renderer,
        )  # we have merged mvt1 and mvt2
        use_adapter = oracle_prior_adapter_rank > 0
        if oracle_relation_anchor_rank > 0:
            adapter_class = OracleRelationAnchorFeatureAdapter
        elif oracle_relation_gated_adapter:
            adapter_class = OracleRelationGatedFeatureAdapter
        else:
            adapter_class = OraclePriorFeatureAdapter
        adapter_kwargs = {'prior_channels': oracle_prior_channels}
        if oracle_relation_anchor_rank > 0:
            adapter_kwargs['anchor_rank'] = oracle_relation_anchor_rank
            adapter_kwargs['use_context'] = self.object_conditioning_use_context
            adapter_kwargs['role_conditioning'] = (
                self.object_slots_enabled and self.object_conditioning_shared_action_features
            )
            adapter_kwargs['role_token_dim'] = object_slot_dim
            adapter_kwargs['preserve_role_tokens'] = self.object_conditioning_preserve_role_tokens
        self.oracle_prior_feature_adapter1 = (
            adapter_class(
                self.mvt1.vlm_dim, oracle_prior_adapter_rank,
                **adapter_kwargs,
            )
            if use_adapter else None
        )
        self.oracle_prior_feature_adapter2 = (
            adapter_class(
                self.mvt1.vlm_dim, oracle_prior_adapter_rank,
                **adapter_kwargs,
            )
            if use_adapter and stage_two else None
        )
        slot_kwargs = {
            'feature_channels': self.mvt1.vlm_dim,
            'num_views': self.num_img,
            'num_slots': object_slot_num_slots,
            'slot_dim': object_slot_dim,
            'decoder_layers': object_slot_decoder_layers,
            'num_heads': object_slot_num_heads,
            'point_samples': object_slot_point_samples,
            'confidence_threshold': object_slot_confidence_threshold,
            'use_context': self.object_conditioning_use_context,
            'soft_conditioning': self.object_conditioning_shared_action_features,
        }
        predictor_class = (InternalRoleQueryPredictor
                           if object_slot_predictor_type == 'role_queries'
                           else InternalObjectSlotPredictor)
        self.object_slot_predictor1 = (
            predictor_class(**slot_kwargs)
            if self.object_slots_enabled else None
        )
        self.object_slot_predictor2 = (
            predictor_class(**slot_kwargs, **(
                {'soft_coarse_queries': True,
                 'soft_coarse_null_renorm': self.object_conditioning_soft_coarse_null_renorm}
                if self.object_conditioning_soft_coarse_queries else {}))
            if self.object_slots_enabled and stage_two
            and not (object_slot_predictor_type == 'role_queries'
                     and self.object_conditioning_inherit_coarse_roles) else None
        )
        self.refine_role_mask_head = (
            RoleConditionedRefineMaskHead(self.mvt1.vlm_dim, object_slot_dim,
                                         local_query=self.object_conditioning_refine_local_query,
                                         heatmap_residual=self.object_conditioning_refine_heatmap_residual,
                                         relocalize=self.object_conditioning_refine_relocalize,
                                         confidence_threshold=object_slot_confidence_threshold,
                                         hint_dropout=object_conditioning_refine_hint_dropout)
            if self.object_conditioning_refine_role_masks else None
        )



    def get_pt_loc_on_img(self, pt, mvt1_or_mvt2, dyn_cam_info, out=None):
        """
        :param pt: point for which location on image is to be found. the point
            shoud be in the same reference frame as wpt_local (see forward()),
            even for mvt2
        :param out: output from mvt, when using mvt2, we also need to provide the
            origin location where where the point cloud needs to be shifted
            before estimating the location in the image
        """
        assert len(pt.shape) == 3
        bs, _np, x = pt.shape
        assert x == 3

        assert isinstance(mvt1_or_mvt2, bool)
        if mvt1_or_mvt2:
            assert out is None
            out = self.mvt1.get_pt_loc_on_img(pt, dyn_cam_info)
        else:
            assert self.stage_two
            assert out is not None
            assert out['wpt_local1'].shape == (bs, 3)
            pt, _ = mvt_utils.trans_pc(pt, loc=out["wpt_local1"], sca=self.st_sca)
            pt = pt.view(bs, _np, 3)
            out = self.mvt1.get_pt_loc_on_img(pt, dyn_cam_info)

        return out



    def get_wpt(self, out, mvt1_or_mvt2, dyn_cam_info, y_q=None):
        """
        Estimate the q-values given output from mvt
        :param out: output from mvt
        :param y_q: refer to the definition in mvt_single.get_wpt
        """
        assert isinstance(mvt1_or_mvt2, bool)
        if mvt1_or_mvt2:
            wpt = self.mvt1.get_wpt(
                out, dyn_cam_info, y_q,
            )
        else:
            assert self.stage_two
            wpt = self.mvt1.get_wpt(
                out["mvt2"], dyn_cam_info, y_q
            )
            wpt = out["rev_trans"](wpt)

        return wpt

    def _build_oracle_instance_prior(
        self, points, valid, first_stage, full_out,
        sigma,
    ):
        if points is None:
            return None
        if self.oracle_prior_relation and points.ndim != 4:
            raise ValueError(
                'relation mode requires oracle prior points [B,2,P,3]'
            )
        if not self.oracle_prior_relation and points.ndim != 3:
            raise ValueError(
                'single-prior mode requires oracle prior points [B,P,3]'
            )
        relation_shape = None
        if points.ndim == 4:
            batch_size, role_count, num_points, _ = points.shape
            relation_shape = (batch_size, role_count, num_points)
            points = points.reshape(batch_size, role_count * num_points, 3)
        elif points.ndim != 3:
            raise ValueError(
                'oracle prior points must have shape [B,P,3] or [B,R,P,3]'
            )
        projected = self.get_pt_loc_on_img(
            points, mvt1_or_mvt2=first_stage, dyn_cam_info=None,
            out=None if first_stage else full_out,
        )
        if relation_shape is not None:
            batch_size, role_count, num_points = relation_shape
            projected = projected.reshape(
                batch_size, role_count, num_points,
                projected.shape[-2], 2,
            )
            role_priors = [
                rasterize_instance_points(
                    projected[:, role], valid[:, role],
                    (self.img_size, self.img_size), sigma,
                )
                for role in range(role_count)
            ]
            return torch.stack(role_priors, dim=2)
        return rasterize_instance_points(
            projected, valid, (self.img_size, self.img_size), sigma,
        )

    @staticmethod
    def _attach_oracle_instance_prior(stage_out, prior):
        """Attach detached diagnostics without modifying translation logits."""
        if prior is None:
            return
        if prior.ndim == 5:
            stage_out['oracle_target_prior'] = prior[:, :, 0].detach()
            stage_out['oracle_reference_prior'] = prior[:, :, 1].detach()
            stage_out['oracle_instance_prior'] = prior.amax(dim=2).detach()
        else:
            stage_out['oracle_instance_prior'] = prior.detach()



    def render(self, pc, img_feat, img_aug, mvt1_or_mvt2, dyn_cam_info, positive_depth_only=False):
        assert isinstance(mvt1_or_mvt2, bool)

        mvt = self.mvt1
        use_clean_role_xyz = (
            self.object_conditioning_inherit_coarse_roles
            or getattr(self, 'object_slot_predictor_type', 'slots') == 'role_queries'
        )
        chunk_geometry = getattr(mvt, 'oht_return_chunk_geometry', False)
        rendered_geometry = []

        def render_one(points, features, **options):
            if positive_depth_only:
                options['positive_depth_only'] = True
            if not chunk_geometry:
                return self.renderer(points, features, **options)
            count = features.shape[-1]
            # Append true coordinates and coverage without altering legacy RGB,
            # normalized correlation channels, depth or z-buffer correspondence.
            features = torch.cat((features, points, torch.ones_like(points[:, :1])), -1)
            result = self.renderer(points, features, **options)
            rendered_geometry.append(result[..., count:count + 4])
            return torch.cat((result[..., :count], result[..., count + 4:]), -1)

        with torch.no_grad():
            # with autocast(enabled=False):
                if dyn_cam_info is None:
                    dyn_cam_info_itr = (None,) * len(pc)
                else:
                    dyn_cam_info_itr = dyn_cam_info

                if mvt.add_corr:
                    if mvt.norm_corr and not use_clean_role_xyz:
                        img = []
                        for _pc, _img_feat, _dyn_cam_info in zip(
                            pc, img_feat, dyn_cam_info_itr
                        ):
                            # fix when the pc is empty
                            max_pc = 1.0 if len(_pc) == 0 else torch.max(torch.abs(_pc))
                           
                            img.append(
                                render_one(
                                    _pc,
                                    torch.cat((_pc / max_pc, _img_feat), dim=-1),
                                    fix_cam=True,
                                    dyn_cam_info=(_dyn_cam_info,)
                                    if not (_dyn_cam_info is None)
                                    else None,
                                ).unsqueeze(0)
                            )
                    else:
                        img = [
                            render_one(
                                _pc,
                                torch.cat((_pc, _img_feat), dim=-1),
                                fix_cam=True,
                                dyn_cam_info=(_dyn_cam_info,)
                                if not (_dyn_cam_info is None)
                                else None,
                            ).unsqueeze(0)
                            for (_pc, _img_feat, _dyn_cam_info) in zip(
                                pc, img_feat, dyn_cam_info_itr
                            )
                        ]
                else:
                    img = [
                        render_one(
                            _pc,
                            _img_feat,
                            fix_cam=True,
                            dyn_cam_info=(_dyn_cam_info,)
                            if not (_dyn_cam_info is None)
                            else None,
                        ).unsqueeze(0)
                        for (_pc, _img_feat, _dyn_cam_info) in zip(
                            pc, img_feat, dyn_cam_info_itr
                        )
                    ]

        img = torch.cat(img, 0)
        
        img = img.permute(0, 1, 4, 2, 3)
        if chunk_geometry:
            geometry = torch.stack(rendered_geometry).permute(0, 1, 4, 2, 3)
            self._oht_chunk_render_geometry = geometry.detach()

        # for visualization purposes
        if mvt.add_corr:
            mvt.img = img[:, :, 3:].clone().detach()
        else:
            mvt.img = img.clone().detach()

        # Role queries and inherited geometry use the actual cube/crop frame,
        # including independent-refine ablations. RGB/VLM behavior is unchanged.
        clean_role_xyz = (img[:, :, :3].clone()
                          if use_clean_role_xyz and img_aug != 0 else None)
        # image augmentation
        if img_aug != 0:
            stdv = img_aug * torch.rand(1, device=img.device)
            # values in [-stdv, stdv]
            noise = stdv * ((2 * torch.rand(*img.shape, device=img.device)) - 1)
            img = torch.clamp(img + noise, -1, 1)
            if clean_role_xyz is not None:
                img[:, :, :3] = clean_role_xyz

        if mvt.add_pixel_loc:
            bs = img.shape[0]
            pixel_loc = mvt.pixel_loc.to(img.device)
            img = torch.cat(
                (img, pixel_loc.unsqueeze(0).repeat(bs, 1, 1, 1, 1)), dim=2
            )

        return img

    @staticmethod
    def augment_img_feat(img_feat, magnitude):
        """Return per-point RGB features with uniform noise in [-s, s], s ~ U(0, magnitude)."""
        augmented = []
        for x in img_feat:
            stdv = magnitude * torch.rand(1, device=x.device)
            noise = stdv * (2 * torch.rand_like(x) - 1)
            augmented.append(torch.clamp(x + noise, -1, 1))
        return augmented

    def verify_inp(
        self,
        pc,
        img_feat,
        img_aug,
        wpt_local,
        rot_x_y,
    ):
        bs = len(pc)
        assert bs == len(img_feat)

        if not self.training:
            # no img_aug when not training
            assert img_aug == 0
            # assert rot_x_y is None, f"rot_x_y={rot_x_y}"

        if self.training:
            assert (
                (not self.feat_ver == 1)
                or (not wpt_local is None)
            )

            if self.rot_ver == 0:
                assert rot_x_y is None, f"rot_x_y={rot_x_y}"
            elif self.rot_ver == 1:
                assert rot_x_y.shape == (bs, 2), f"rot_x_y.shape={rot_x_y.shape}"
                assert (rot_x_y >= 0).all() and (
                    rot_x_y < self.num_rot
                ).all(), f"rot_x_y={rot_x_y}"
            else:
                assert False

        for _pc, _img_feat in zip(pc, img_feat):
            np, x1 = _pc.shape
            np2, x2 = _img_feat.shape

            assert np == np2
            assert x1 == 3
            assert x2 == self.img_feat_dim


        if not (wpt_local is None):
            bs5, x6 = wpt_local.shape
            assert bs == bs5
            assert x6 == 3, "Does not support wpt_local of shape {wpt_local.shape}"

        if self.training:
            assert (not self.stage_two) or (not wpt_local is None)

    def forward(
        self,
        pc,
        img_feat,
        img_aug=0,
        wpt_local=None,
        rot_x_y=None,
        language_goal=None,
        oracle_prior_points=None,
        oracle_prior_valid=None,
        oracle_prior_sigma=2.0,
        oracle_relation_state=None,
        oracle_compute_base=False,
        current_state=None,
        oht_chunk_tcp_local=None,
        oht_chunk_tcp_scale=None,
        slot_guided_geometry=None,
        **kwargs,
    ):
        """
        :param pc: list of tensors, each tensor of shape (num_points, 3)
        :param img_feat: list tensors, each tensor of shape
            (bs, num_points, img_feat_dim)
        :param proprio: tensor of shape (bs, priprio_dim)
        :param lang_emb: tensor of shape (bs, lang_len, lang_dim)
        :param img_aug: (float) magnitude of augmentation in rgb image
        :param wpt_local: gt location of the wpt in 3D, tensor of shape
            (bs, 3)
        :param rot_x_y: (bs, 2) rotation in x and y direction
        :param language_goal: str (bs,)language instruction
        """
        if slot_guided_geometry is not None:
            from bridgevla.models.slot_guided_geometry import (
                AuthorizedGeometry, OfflineGeometry, OnlineGeometry, OracleOnlineGeometry,
                freeze_for_geometry_inference, geometry_for_render, oracle_sam3_prior_points,
            )
            if self.training or img_aug != 0 or torch.is_grad_enabled():
                raise ValueError('slot-guided SAM3 requires eval with no augmentation')
            if not isinstance(slot_guided_geometry, (AuthorizedGeometry, OfflineGeometry, OnlineGeometry, OracleOnlineGeometry)):
                raise ValueError('slot-guided SAM3 requires authorized geometry')
            slot_guided_geometry.verify()
            oracle_only = not self.object_slots_enabled
            if (not hasattr(self.oracle_prior_feature_adapter1, 'forward_with_anchor')
                    and not (oracle_only and hasattr(self.oracle_prior_feature_adapter1, '_relation_components'))):
                raise ValueError('SAM3 geometry requires an existing Relation/Anchor adapter')
            if not self.object_slots_enabled:
                if oracle_prior_points is not None:
                    raise ValueError('GT prompts cannot enter the Slot-free action branch as raw Oracle points')
                oracle_prior_points, oracle_prior_valid = oracle_sam3_prior_points(slot_guided_geometry)
            adapters = [self.oracle_prior_feature_adapter1]
            if self.stage_two:
                adapters.append(self.oracle_prior_feature_adapter2)
            if any(not hasattr(adapter, 'forward_with_anchor')
                   and not (oracle_only and hasattr(adapter, '_relation_components')) for adapter in adapters):
                raise ValueError('SAM3 geometry requires an existing Relation/Anchor in every action stage')
            if (self.object_slots_enabled and self.object_slot_predictor_type != 'slots'
                    and any(not getattr(adapter, 'role_conditioning', False) for adapter in adapters)):
                raise ValueError('slot-guided SAM3 requires existing role_conditioning=True Anchor adapters')
            freeze_for_geometry_inference(self)
        if current_state is not None:
            if oracle_relation_state is not None:
                raise ValueError('pass current_state or legacy oracle_relation_state, not both')
            oracle_relation_state = current_state
        self.verify_inp(
            pc=pc,
            img_feat=img_feat,
            img_aug=img_aug,
            wpt_local=wpt_local,
            rot_x_y=rot_x_y,
        )
        chunk_pc = pc  # Preserve global cube coordinates before key-centered refinement.
        with torch.no_grad():
            if self.training and (self.img_aug_2 != 0):
                img_feat = self.augment_img_feat(img_feat, self.img_aug_2)

            img = self.render(
                pc=pc,
                img_feat=img_feat,
                img_aug=img_aug,
                mvt1_or_mvt2=True,
                dyn_cam_info=None,
            )
        if self.training:
            wpt_local_stage_one = wpt_local  
            wpt_local_stage_one = wpt_local_stage_one.clone().detach()
        else:
            wpt_local_stage_one = wpt_local

        oracle_prior1 = self._build_oracle_instance_prior(
            oracle_prior_points, oracle_prior_valid, True, None,
            oracle_prior_sigma,
        )
        policy_prior1 = None if self.object_slots_enabled else oracle_prior1
        policy_valid1 = None if self.object_slots_enabled else oracle_prior_valid
        policy_points1 = None if self.object_slots_enabled else oracle_prior_points
        
   
        out = self.mvt1(
            img=img,
            wpt_local=wpt_local_stage_one,
            rot_x_y=rot_x_y,
            language_goal=language_goal,
            forward_no_feat=True,
            oracle_prior_heatmap=policy_prior1,
            oracle_prior_valid=policy_valid1,
            oracle_relation_points=policy_points1,
            oracle_relation_state=oracle_relation_state,
            **({'slot_guided_geometry': geometry_for_render(
                slot_guided_geometry, pc, norm_corr=self.mvt1.norm_corr,
                clean_xyz=(not self.object_slots_enabled or self.object_conditioning_inherit_coarse_roles
                           or self.object_slot_predictor_type == 'role_queries'))}
               if slot_guided_geometry is not None else {}),
            object_slot_predictor=(self.object_slot_predictor1 if self.object_slots_enabled else None),
            object_conditioning_shared_action_features=self.object_conditioning_shared_action_features,
            object_conditioning_use_context=self.object_conditioning_use_context,
            object_slot_target_heatmap=(
                oracle_prior1 if self.object_slots_enabled else None
            ),
            oracle_adapter_translation_only=(
                self.oracle_adapter_translation_only
            ),
            oracle_feature_adapter=(
                self.oracle_prior_feature_adapter1
                if oracle_prior1 is not None or self.object_slots_enabled else None
            ),
            oracle_compute_base=oracle_compute_base,
            # forward_no_feat=False,
            **kwargs,
        )
        if not self.object_slots_enabled:
            self._attach_oracle_instance_prior(out, oracle_prior1)
        elif oracle_prior_points is not None and self.object_slot_predictor_type == 'role_queries':
            # Training labels only: attach after policy forward and never put
            # them in the inherited role packet or action conditioning.
            out['object_role_visible_support'] = visible_role_support(
                oracle_prior_points, oracle_prior_valid, img[:, :, :3],
                lambda points: self.mvt1.get_pt_loc_on_img(points, dyn_cam_info=None))
        out["mvt1_ori_img"]=img.clone().detach()
        if getattr(self.mvt1, 'oht_return_chunk_geometry', False):
            from bridgevla.mvt.chunk_geometry import pool_chunk_geometry
            geometry = self._oht_chunk_render_geometry
            out['oht_chunk_xyz'], out['oht_chunk_valid'] = pool_chunk_geometry(
                geometry[:, :, :3], geometry[:, :, 3:4], out['oht_chunk_grid_shape'])
        def visualize_tensor(tensor, save_path=None):
            """
            Visualize a tensor of shape (3, 3, 224, 224) as three separate images.
            Each image will show the three channels (RGB) of the corresponding view.
            
            Args:
                tensor: torch.Tensor of shape (3, 3, 224, 224)
                save_path: str, path to save the visualization. If None, only display the image.
            """
            # Convert tensor to numpy array
            tensor_np = tensor.detach().cpu().numpy()
            
            # Create a figure with 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Normalize the values to [0, 1] range
            tensor_np = (tensor_np - tensor_np.min()) / (tensor_np.max() - tensor_np.min())
            
            # Plot each view
            for i in range(3):
                # Transpose from (3, 224, 224) to (224, 224, 3) for RGB display
                img = np.transpose(tensor_np[i], (1, 2, 0))
                axes[i].imshow(img)
                axes[i].set_title(f'View {i+1}')
                axes[i].axis('off')
            
            plt.tight_layout()
            
            if save_path is not None:
                # Create directory if it doesn't exist
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Image saved to {save_path}")
            
            plt.show()
        # visualize_tensor(img[0,:,3:6], save_path="/PATH_TO_SAVE_DIR/debug.png")
        if self.stage_two:
            with torch.no_grad():
                # adding then noisy location for training
                if self.training:
                    # noise is added so that the wpt_local2 is not exactly at
                    # the center of the pc
                    wpt_local_stage_one_noisy = mvt_utils.add_uni_noi(
                        wpt_local_stage_one.clone().detach(), 2 * self.st_wpt_loc_aug
                    )
                    pc, rev_trans = mvt_utils.trans_pc(
                        pc, loc=wpt_local_stage_one_noisy, sca=self.st_sca
                    )

                    if self.st_wpt_loc_inp_no_noise:
                        wpt_local2, _ = mvt_utils.trans_pc(
                            wpt_local, loc=wpt_local_stage_one_noisy, sca=self.st_sca
                        )
                    else:
                        wpt_local2, _ = mvt_utils.trans_pc(
                            wpt_local, loc=wpt_local_stage_one, sca=self.st_sca
                        )

                else:
                    # bs, 3
                    wpt_local = self.get_wpt(
                        out, y_q=None, mvt1_or_mvt2=True,
                        dyn_cam_info=None,
                    )
                    pc, rev_trans = mvt_utils.trans_pc(
                        pc, loc=wpt_local, sca=self.st_sca
                    )
                    # bad name!
                    wpt_local_stage_one_noisy = wpt_local

                    # must pass None to mvt2 while in eval
                    wpt_local2 = None

                img = self.render(
                    pc=pc,
                    img_feat=img_feat,
                    img_aug=img_aug,
                    mvt1_or_mvt2=False,
                    dyn_cam_info=None,
                )
        
            out['wpt_local1'] = wpt_local_stage_one_noisy
            out['rev_trans'] = rev_trans
            inherited_roles = None
            if self.object_conditioning_inherit_coarse_roles:
                # Outside no_grad: global soft tokens/geometry retain action
                # gradients. Only discrete projected point hints are detached.
                inherited_roles = inherit_coarse_roles(
                    out, wpt_local_stage_one_noisy, self.st_sca, img[:, :, :3],
                    lambda points: self.mvt1.get_pt_loc_on_img(points, dyn_cam_info=None),
                    sigma=oracle_prior_sigma,
                )
                if getattr(self, 'object_conditioning_refine_heatmap_residual', False):
                    # Preserve raw conditional T/R scores; the inherited NULL
                    # posterior is applied once by the refine head.
                    projected = reproject_role_heatmaps(
                        out['object_slot_mask_logits'].float().sigmoid(),
                        out['mvt1_ori_img'][:, :, :3], img[:, :, :3],
                        wpt_local_stage_one_noisy, self.st_sca,
                        lambda points: self.mvt1.get_pt_loc_on_img(points, dyn_cam_info=None),
                        out['object_slot_role_token_valid'])
                    inherited_roles['projected_role_probabilities'] = projected['probabilities']
                    inherited_roles['projected_role_valid'] = projected['valid']
            oracle_prior2 = self._build_oracle_instance_prior(
                oracle_prior_points, oracle_prior_valid, False, out,
                oracle_prior_sigma,
            )
            oracle_relation_points2 = oracle_prior_points
            if (
                self.oracle_relation_gated_adapter
                and oracle_prior_points is not None
            ):
                oracle_point_shape = oracle_prior_points.shape
                oracle_relation_points2, _ = mvt_utils.trans_pc(
                    oracle_prior_points.reshape(
                        oracle_prior_points.shape[0], -1, 3,
                    ),
                    loc=wpt_local_stage_one_noisy,
                    sca=self.st_sca,
                )
                oracle_relation_points2 = oracle_relation_points2.reshape(
                    oracle_point_shape
                )
            out_mvt2 = self.mvt1(
                img=img,
                wpt_local=wpt_local2,
                rot_x_y=rot_x_y,
                language_goal=language_goal,
                forward_no_feat=False,
                oracle_prior_heatmap=(
                    None if self.object_slots_enabled else oracle_prior2
                ),
                oracle_prior_valid=(
                    None if self.object_slots_enabled else oracle_prior_valid
                ),
                oracle_relation_points=(
                    None if self.object_slots_enabled else oracle_relation_points2
                ),
                oracle_relation_state=oracle_relation_state,
                object_slot_predictor=(None if inherited_roles is not None or not self.object_slots_enabled
                                       else self.object_slot_predictor2),
                inherited_object_roles=inherited_roles,
                **({'slot_guided_geometry': geometry_for_render(
                    slot_guided_geometry.transformed(
                        lambda p: self.st_sca * (p - wpt_local_stage_one_noisy[:, None, None])),
                    pc, norm_corr=self.mvt1.norm_corr,
                    clean_xyz=(not self.object_slots_enabled or self.object_conditioning_inherit_coarse_roles
                               or self.object_slot_predictor_type == 'role_queries'))}
                   if slot_guided_geometry is not None else {}),
                coarse_query_context=(
                    {'coarse_role_tokens': out['object_slot_role_tokens'],
                     'coarse_reference_null_probability': out['object_slot_reference_null_probability']}
                    if getattr(self, 'object_conditioning_soft_coarse_queries', False) else None
                ),
                refine_role_mask_head=self.refine_role_mask_head,
                refine_mask_detach=self.object_conditioning_refine_mask_detach,
                object_conditioning_shared_action_features=self.object_conditioning_shared_action_features,
                object_conditioning_use_context=self.object_conditioning_use_context,
                object_slot_target_heatmap=(
                    oracle_prior2 if self.object_slots_enabled else None
                ),
                oracle_adapter_translation_only=(
                    self.oracle_adapter_translation_only
                ),
                oracle_feature_adapter=(
                    self.oracle_prior_feature_adapter2
                    if oracle_prior2 is not None or self.object_slots_enabled else None
                ),
                oracle_compute_base=oracle_compute_base,
                **kwargs,
            )
            if not self.object_slots_enabled:
                self._attach_oracle_instance_prior(out_mvt2, oracle_prior2)
            elif oracle_prior_points is not None and (self.object_slot_predictor_type == 'role_queries'
                                                     or self.object_conditioning_refine_role_masks):
                out_mvt2['object_role_visible_support'] = visible_role_support(
                    oracle_relation_points2, oracle_prior_valid, img[:, :, :3],
                    lambda points: self.mvt1.get_pt_loc_on_img(points, dyn_cam_info=None))

            out["wpt_local1"] = wpt_local_stage_one_noisy
            out["rev_trans"] = rev_trans 
            out["mvt2"] = out_mvt2
            out["mvt2_ori_img"]=img.clone().detach()
            if getattr(self.mvt1, 'oht_return_chunk_geometry', False):
                geometry = self._oht_chunk_render_geometry
                out_mvt2['oht_chunk_xyz'], out_mvt2['oht_chunk_valid'] = pool_chunk_geometry(
                    geometry[:, :, :3], geometry[:, :, 3:4], out_mvt2['oht_chunk_grid_shape'])

        if oht_chunk_tcp_local is not None:
            if not getattr(self.mvt1, 'oht_return_chunk_geometry', False):
                raise ValueError('TCP context requires chunk geometry')
            with torch.no_grad():
                if oht_chunk_tcp_local.shape != (len(chunk_pc), 3):
                    raise ValueError('TCP crop centers must have shape [B,3]')
                if oht_chunk_tcp_scale is None or oht_chunk_tcp_scale.shape != (len(chunk_pc),):
                    raise ValueError('TCP crop scales must have shape [B]')
                if (not torch.isfinite(oht_chunk_tcp_local).all()
                        or not torch.isfinite(oht_chunk_tcp_scale).all()
                        or not (oht_chunk_tcp_scale > 0).all()):
                    raise ValueError('TCP crop requires finite centers and positive scales')
                centers, scales = oht_chunk_tcp_local, oht_chunk_tcp_scale[:, None]
                local_pc = [scale * (points - center)
                            for points, center, scale in zip(chunk_pc, centers, scales)]
                # Explicitly crop in all three axes, including camera depth.
                masks = [torch.isfinite(points).all(-1) & (points.abs() <= 1).all(-1)
                         for points in local_pc]
                local_pc = [points[mask] for points, mask in zip(local_pc, masks)]
                local_features = [features[mask] for features, mask in zip(img_feat, masks)]
                local_img = self.render(local_pc, local_features, 0., False, None, positive_depth_only=True)
                geometry = self._oht_chunk_render_geometry
            # Share weights, retain gradients only when the caller requests them.
            local_out = self.mvt1(img=local_img, wpt_local=None, language_goal=language_goal,
                                  forward_no_feat=True, chunk_tokens_only=True)
            from bridgevla.mvt.chunk_geometry import pool_chunk_geometry
            local_out['oht_chunk_xyz'], local_out['oht_chunk_valid'] = pool_chunk_geometry(
                geometry[:, :, :3], geometry[:, :, 3:4], local_out['oht_chunk_grid_shape'])
            out['oht_chunk_tcp'] = local_out
            out['oht_chunk_tcp_rev_trans'] = lambda value: value / scales + centers
            out['oht_chunk_tcp_center'] = centers.detach()
            out['oht_chunk_tcp_ori_img'] = local_img.detach()
        return out




if __name__ == "__main__":
    cfg = get_cfg_defaults()
    mvt = MVT(**cfg)
    breakpoint()
