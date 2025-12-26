# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from pathlib import Path
from typing import Literal, Optional, Union

import cv2
import decord
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin  # used for model hub
from tqdm import tqdm

from models.SpaTrackV2.models.SpaTrack import SpaTrack2

class Predictor(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self, args=None):
        super().__init__()
        self.args = args
        self.spatrack = SpaTrack2(loggers=[None, None, None], **args)
        self.S_wind = args["Track_cfg"]["s_wind"]
        self.overlap = args["Track_cfg"]["overlap"]

    def to(self, device: Union[str, torch.device]):
        self.spatrack.to(device)
        if self.spatrack.base_model is not None:
            self.spatrack.base_model.to(device)

    def forward(self, video: str|torch.Tensor|np.ndarray,
                 depth: str|torch.Tensor|np.ndarray=None,
                 unc_metric: str|torch.Tensor|np.ndarray=None,
                 intrs: str|torch.Tensor|np.ndarray=None,
                 extrs: str|torch.Tensor|np.ndarray=None,
                 queries=None, queries_3d=None, iters_track=4,
                 full_point=False, fps=30, track2d_gt=None, 
                 fixed_cam=False, query_no_BA=False, stage=0,
                 support_frame=0, replace_ratio=0.6):
        """
        video: this could be a path to a video, a tensor of shape (T, C, H, W) or a numpy array of shape (T, C, H, W)
        queries: (B, N, 2)
        """
        # Get device from model parameters
        device = next(self.parameters()).device

        if isinstance(video, str):
            video = decord.VideoReader(video)
            video = video[::fps].asnumpy()  # Convert to numpy array
            video = np.array(video)  # Ensure numpy array
            video = torch.from_numpy(video).permute(0, 3, 1, 2).float().to(device)
        elif isinstance(video, np.ndarray):
            video = torch.from_numpy(video).float().to(device)
        elif isinstance(video, torch.Tensor):
            video = video.to(device)

        if isinstance(depth, np.ndarray):
            depth = torch.from_numpy(depth).float().to(device)
        elif isinstance(depth, torch.Tensor) and depth.device != device:
            depth = depth.to(device)
        if isinstance(intrs, np.ndarray):
            intrs = torch.from_numpy(intrs).float().to(device)
        elif isinstance(intrs, torch.Tensor) and intrs.device != device:
            intrs = intrs.to(device)
        if isinstance(extrs, np.ndarray):
            extrs = torch.from_numpy(extrs).float().to(device)
        elif isinstance(extrs, torch.Tensor) and extrs.device != device:
            extrs = extrs.to(device)
        if isinstance(unc_metric, np.ndarray):
            unc_metric = torch.from_numpy(unc_metric).float().to(device)
        elif isinstance(unc_metric, torch.Tensor) and unc_metric.device != device:
            unc_metric = unc_metric.to(device)

        T_, C, H, W = video.shape
        step_slide = self.S_wind - self.overlap
        if T_ > self.S_wind:
            
            num_windows = (T_ - self.S_wind + step_slide) // step_slide 
            T = num_windows * step_slide + self.S_wind
            pad_len = T - T_

            video = torch.cat([video, video[-1:].repeat(T-video.shape[0], 1, 1, 1)], dim=0)
            if depth is not None:
                depth = torch.cat([depth, depth[-1:].repeat(T-depth.shape[0], 1, 1)], dim=0)
            if intrs is not None:
                intrs = torch.cat([intrs, intrs[-1:].repeat(T-intrs.shape[0], 1, 1)], dim=0)
            if extrs is not None:
                extrs = torch.cat([extrs, extrs[-1:].repeat(T-extrs.shape[0], 1, 1)], dim=0)
            if unc_metric is not None:
                unc_metric = torch.cat([unc_metric, unc_metric[-1:].repeat(T-unc_metric.shape[0], 1, 1)], dim=0)
        with torch.no_grad():
            ret = self.spatrack.forward_stream(video, queries, T_org=T_,
                                                depth=depth, intrs=intrs, unc_metric_in=unc_metric, extrs=extrs, queries_3d=queries_3d,
                                                window_len=self.S_wind, overlap_len=self.overlap, track2d_gt=track2d_gt, full_point=full_point, iters_track=iters_track,
                                                fixed_cam=fixed_cam, query_no_BA=query_no_BA, stage=stage, support_frame=support_frame, replace_ratio=replace_ratio) + (video[:T_],)
            
        return ret

    
        
        