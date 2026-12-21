"""Self-contained PyTorch inference wrapper for WASB-SBDT (BMVC 2023) 3-frame temporal soccer ball HRNet.

Takes 3 consecutive RGB frames (t-1, t, t+1) resized to 288x512, runs the pretrained soccer HRNet
(wasb_soccer_best.pth.tar, ~5.8 MB) on MPS/CUDA/CPU, and extracts sub-pixel heatmap peak coordinates
in full 1080p frame space (plus optional cropped turf-band tiling for tiny distant balls).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

BN_MOMENTUM = 0.1

DEFAULT_WASB_CFG = {
    "frames_in": 3,
    "frames_out": 3,
    "inp_height": 288,
    "inp_width": 512,
    "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1,
            "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 1,
                "BLOCK": "BOTTLENECK",
                "NUM_BLOCKS": [1],
                "NUM_CHANNELS": [32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE2": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 2,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2],
                "NUM_CHANNELS": [16, 32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE3": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 3,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64],
                "FUSE_METHOD": "SUM",
            },
            "STAGE4": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 4,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64, 128],
                "FUSE_METHOD": "SUM",
            },
            "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
        }
    },
}


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class _HighResolutionModule(nn.Module):
    def __init__(
        self,
        num_branches: int,
        blocks,
        num_blocks: list[int],
        num_inchannels: list[int],
        num_channels: list[int],
        fuse_method: str,
        multi_scale_output: bool = True,
    ):
        super().__init__()
        self.num_inchannels = list(num_inchannels)
        self.fuse_method = fuse_method
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(num_branches, blocks, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(True)

    def _make_one_branch(self, branch_index: int, block, num_blocks: list[int], num_channels: list[int], stride: int = 1):
        downsample = None
        if stride != 1 or self.num_inchannels[branch_index] != num_channels[branch_index] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.num_inchannels[branch_index],
                    num_channels[branch_index] * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(num_channels[branch_index] * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(self.num_inchannels[branch_index], num_channels[branch_index], stride, downsample)]
        self.num_inchannels[branch_index] = num_channels[branch_index] * block.expansion
        for _ in range(1, num_blocks[branch_index]):
            layers.append(block(self.num_inchannels[branch_index], num_channels[branch_index]))
        return nn.Sequential(*layers)

    def _make_branches(self, num_branches: int, block, num_blocks: list[int], num_channels: list[int]):
        return nn.ModuleList([self._make_one_branch(i, block, num_blocks, num_channels) for i in range(num_branches)])

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        num_branches = self.num_branches
        num_inchannels = self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(
                        nn.Sequential(
                            nn.Conv2d(num_inchannels[j], num_inchannels[i], 1, 1, 0, bias=False),
                            nn.BatchNorm2d(num_inchannels[i]),
                            nn.Upsample(scale_factor=2 ** (j - i), mode="nearest"),
                        )
                    )
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(num_inchannels[j], num_inchannels[i], 3, 2, 1, bias=False),
                                    nn.BatchNorm2d(num_inchannels[i]),
                                )
                            )
                        else:
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(num_inchannels[j], num_inchannels[j], 3, 2, 1, bias=False),
                                    nn.BatchNorm2d(num_inchannels[j]),
                                    nn.ReLU(True),
                                )
                            )
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self) -> list[int]:
        return self.num_inchannels

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                y = y + (x[j] if i == j else self.fuse_layers[i][j](x[j]))
            x_fuse.append(self.relu(y))
        return x_fuse


_BLOCKS_DICT = {"BASIC": _BasicBlock, "BOTTLENECK": _Bottleneck}


class WASBHRNet(nn.Module):
    """Exact HRNet architecture matching official nttcom/WASB-SBDT soccer checkpoints."""

    def __init__(self, cfg: dict = DEFAULT_WASB_CFG):
        super().__init__()
        self._frames_in = cfg["frames_in"]
        self._frames_out = cfg["frames_out"]
        self._out_scales = cfg["out_scales"]
        extra = cfg["MODEL"]["EXTRA"]
        stem_strides = extra["STEM"]["STRIDES"]
        stem_inplanes = extra["STEM"]["INPLANES"]

        self.conv1 = nn.Conv2d(3 * self._frames_in, stem_inplanes, 3, stride=stem_strides[0], padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_inplanes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(stem_inplanes, stem_inplanes, 3, stride=stem_strides[1], padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(stem_inplanes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        self.stage1_cfg = extra["STAGE1"]
        b1 = _BLOCKS_DICT[self.stage1_cfg["BLOCK"]]
        c1 = self.stage1_cfg["NUM_CHANNELS"][0]
        self.layer1 = self._make_layer(b1, stem_inplanes, c1, self.stage1_cfg["NUM_BLOCKS"][0])
        stage1_out = b1.expansion * c1

        self.stage2_cfg = extra["STAGE2"]
        b2 = _BLOCKS_DICT[self.stage2_cfg["BLOCK"]]
        c2 = [c * b2.expansion for c in self.stage2_cfg["NUM_CHANNELS"]]
        self.transition1 = self._make_transition_layer([stage1_out], c2)
        self.stage2, pre_ch = self._make_stage(self.stage2_cfg, c2)

        self.stage3_cfg = extra["STAGE3"]
        b3 = _BLOCKS_DICT[self.stage3_cfg["BLOCK"]]
        c3 = [c * b3.expansion for c in self.stage3_cfg["NUM_CHANNELS"]]
        self.transition2 = self._make_transition_layer(pre_ch, c3)
        self.stage3, pre_ch = self._make_stage(self.stage3_cfg, c3)

        self.stage4_cfg = extra["STAGE4"]
        b4 = _BLOCKS_DICT[self.stage4_cfg["BLOCK"]]
        c4 = [c * b4.expansion for c in self.stage4_cfg["NUM_CHANNELS"]]
        self.transition3 = self._make_transition_layer(pre_ch, c4)
        self.stage4, pre_ch = self._make_stage(self.stage4_cfg, c4, multi_scale_output=True)

        self.num_deconvs = extra["DECONV"]["NUM_DECONVS"]
        self.deconv_layers = nn.ModuleList([])
        ksize = extra["FINAL_CONV_KERNEL"]
        self.final_layers = nn.ModuleList(
            [nn.Conv2d(pre_ch[s], self._frames_out, kernel_size=ksize) for s in self._out_scales]
        )

    def _make_transition_layer(self, pre_ch: list[int], cur_ch: list[int]) -> nn.ModuleList:
        n_cur, n_pre = len(cur_ch), len(pre_ch)
        layers = []
        for i in range(n_cur):
            if i < n_pre:
                if cur_ch[i] != pre_ch[i]:
                    layers.append(
                        nn.Sequential(
                            nn.Conv2d(pre_ch[i], cur_ch[i], 3, 1, 1, bias=False),
                            nn.BatchNorm2d(cur_ch[i], momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
                else:
                    layers.append(None)
            else:
                conv3x3s = []
                for j in range(i + 1 - n_pre):
                    inch = pre_ch[-1]
                    outch = cur_ch[i] if j == i - n_pre else inch
                    conv3x3s.append(
                        nn.Sequential(
                            nn.Conv2d(inch, outch, 3, 2, 1, bias=False),
                            nn.BatchNorm2d(outch, momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
                layers.append(nn.Sequential(*conv3x3s))
        return nn.ModuleList(layers)

    def _make_layer(self, block, inplanes: int, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(inplanes, planes))
        return nn.Sequential(*layers)

    def _make_stage(self, layer_cfg: dict, num_inchannels: list[int], multi_scale_output: bool = True):
        modules = []
        block = _BLOCKS_DICT[layer_cfg["BLOCK"]]
        for i in range(layer_cfg["NUM_MODULES"]):
            reset_mso = not (not multi_scale_output and i == layer_cfg["NUM_MODULES"] - 1)
            modules.append(
                _HighResolutionModule(
                    layer_cfg["NUM_BRANCHES"],
                    block,
                    layer_cfg["NUM_BLOCKS"],
                    num_inchannels,
                    layer_cfg["NUM_CHANNELS"],
                    layer_cfg["FUSE_METHOD"],
                    reset_mso,
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()
        return nn.Sequential(*modules), num_inchannels

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)

        x_list = [self.transition1[i](x) if self.transition1[i] is not None else x for i in range(self.stage2_cfg["NUM_BRANCHES"])]
        y_list = self.stage2(x_list)

        x_list = [
            self.transition2[i](y_list[-1]) if self.transition2[i] is not None else y_list[i]
            for i in range(self.stage3_cfg["NUM_BRANCHES"])
        ]
        y_list = self.stage3(x_list)

        x_list = [
            self.transition3[i](y_list[-1]) if self.transition3[i] is not None else y_list[i]
            for i in range(self.stage4_cfg["NUM_BRANCHES"])
        ]
        y_list = self.stage4(x_list)

        return {s: self.final_layers[idx](y_list[s]) for idx, s in enumerate(self._out_scales)}


class WASBSoccerBallDetector:
    """Fast 3-frame temporal soccer ball detector powered by pretrained WASB-SBDT HRNet."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def __init__(self, weights_path: str | Path, device: str = "mps") -> None:
        self.device = device
        self.inp_w = 512
        self.inp_h = 288
        self.model = WASBHRNet(DEFAULT_WASB_CFG)
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(cleaned, strict=True)
        self.model.to(device).eval()

    def _prep_frame(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.inp_w, self.inp_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
        return (arr - self.MEAN) / self.STD

    def _extract_peaks(
        self,
        hm: np.ndarray,
        orig_w: int,
        orig_h: int,
        offset_xy: tuple[float, float] = (0.0, 0.0),
        score_thresh: float = 0.35,
        max_peaks: int = 3,
    ) -> list[tuple[float, float, float]]:
        """Extract sub-pixel weighted centroids (x, y, peak_prob) from a 288x512 sigmoid heatmap."""
        if float(hm.max()) < score_thresh:
            return []
        mask = (hm >= score_thresh).astype(np.uint8)
        n_lbl, labels = cv2.connectedComponents(mask)
        sx = orig_w / float(self.inp_w)
        sy = orig_h / float(self.inp_h)
        ox, oy = offset_xy
        peaks: list[tuple[float, float, float]] = []
        for m in range(1, n_lbl):
            ys, xs = np.where(labels == m)
            ws = hm[ys, xs]
            w_sum = float(ws.sum())
            if w_sum <= 1e-6:
                continue
            cx = float(np.sum(xs * ws) / w_sum) * sx + ox
            cy = float(np.sum(ys * ws) / w_sum) * sy + oy
            peak_p = float(ws.max())
            peaks.append((cx, cy, peak_p))
        peaks.sort(key=lambda p: p[2], reverse=True)
        return peaks[:max_peaks]

    @torch.no_grad()
    def detect_triplet_batch(
        self,
        triplets_bgr: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        offsets_xy: Optional[list[tuple[float, float]]] = None,
        score_thresh: float = 0.35,
        max_peaks: int = 3,
    ) -> list[list[tuple[float, float, float]]]:
        """Run a batch of (f_{t-1}, f_t, f_{t+1}) BGR crops and return center-frame peaks [(x, y, prob)]."""
        if not triplets_bgr:
            return []
        tensors = []
        sizes = []
        for f0, f1, f2 in triplets_bgr:
            h, w = f1.shape[:2]
            sizes.append((w, h))
            stacked = np.concatenate([self._prep_frame(f0), self._prep_frame(f1), self._prep_frame(f2)], axis=0)
            tensors.append(stacked)
        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
        hms = torch.sigmoid(self.model(batch)[0]).cpu().numpy()  # (B, 3, 288, 512)

        if offsets_xy is None:
            offsets_xy = [(0.0, 0.0)] * len(triplets_bgr)
        out: list[list[tuple[float, float, float]]] = []
        for i, ((w, h), off) in enumerate(zip(sizes, offsets_xy)):
            # Channel 1 corresponds to the center frame f_t
            out.append(self._extract_peaks(hms[i, 1], w, h, offset_xy=off, score_thresh=score_thresh, max_peaks=max_peaks))
        return out
