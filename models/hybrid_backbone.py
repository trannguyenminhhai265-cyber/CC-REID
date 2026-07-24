import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import torch
import torchvision
from torch import nn
from torch.nn import init
from models.utils import pooling


def _patch_resample_pos_embed_for_old_torch():
    """timm's dynamic_img_size position-embedding resize unconditionally calls
    F.interpolate(..., antialias=...), but that kwarg doesn't exist at all on
    torch<1.11 (this project pins torch==1.10.0+cu113 on Windows) -- passing
    it raises TypeError regardless of value. Rather than upgrading torch,
    which previously corrupted the CUDA install on this machine when done via
    conda, swap in a copy of timm's own resize logic with that one kwarg
    dropped from the F.interpolate call. Idempotent and scoped to timm's
    vision_transformer module only.
    """
    import math
    import torch
    import torch.nn.functional as F
    import timm.models.vision_transformer as vit_module

    if getattr(vit_module.resample_abs_pos_embed, '_no_antialias_patch', False):
        return

    def _resample_abs_pos_embed_no_antialias(
        posemb, new_size, old_size=None, num_prefix_tokens=1,
        interpolation='bicubic', antialias=True, verbose=False,
    ):
        num_pos_tokens = posemb.shape[1]
        num_new_tokens = new_size[0] * new_size[1] + num_prefix_tokens
        if num_new_tokens == num_pos_tokens and new_size[0] == new_size[1]:
            return posemb

        if old_size is None:
            hw = int(math.sqrt(num_pos_tokens - num_prefix_tokens))
            old_size = hw, hw

        if num_prefix_tokens:
            posemb_prefix, posemb = posemb[:, :num_prefix_tokens], posemb[:, num_prefix_tokens:]
        else:
            posemb_prefix, posemb = None, posemb

        embed_dim = posemb.shape[-1]
        orig_dtype = posemb.dtype
        posemb = posemb.float()
        posemb = posemb.reshape(1, old_size[0], old_size[1], -1).permute(0, 3, 1, 2)
        posemb = F.interpolate(posemb, size=new_size, mode=interpolation)
        posemb = posemb.permute(0, 2, 3, 1).reshape(1, -1, embed_dim)
        posemb = posemb.to(orig_dtype)

        if posemb_prefix is not None:
            posemb = torch.cat([posemb_prefix, posemb], dim=1)

        return posemb

    _resample_abs_pos_embed_no_antialias._no_antialias_patch = True
    vit_module.resample_abs_pos_embed = _resample_abs_pos_embed_no_antialias


class _CNNBranchPooled(nn.Module):
    """ResNet50 conv trunk + the SAME configurable global pooling as the
    standalone ResNet50 backbone (models/img_resnet.py), stopping just
    before its own BatchNorm1d. HybridCNNViT applies one shared BN AFTER
    concatenating this with the ViT branch, so the per-branch BN is
    intentionally left out here (avoids double-normalizing the CNN half).

    out_dim follows MODEL.POOLING.NAME exactly like the plain ResNet50
    backbone: 2048 for 'avg'/'max'/'gem', 4096 for 'maxavg' (the project
    default), since 'maxavg' concatenates max- and avg-pooled features.
    """
    def __init__(self, config):
        super().__init__()
        resnet50 = torchvision.models.resnet50(pretrained=True)
        if config.MODEL.RES4_STRIDE == 1:
            resnet50.layer4[0].conv2.stride = (1, 1)
            resnet50.layer4[0].downsample[0].stride = (1, 1)
        self.base = nn.Sequential(*list(resnet50.children())[:-2])

        if config.MODEL.POOLING.NAME == 'avg':
            self.globalpooling = nn.AdaptiveAvgPool2d(1)
            self.out_dim = 2048
        elif config.MODEL.POOLING.NAME == 'max':
            self.globalpooling = nn.AdaptiveMaxPool2d(1)
            self.out_dim = 2048
        elif config.MODEL.POOLING.NAME == 'gem':
            self.globalpooling = pooling.GeMPooling(p=config.MODEL.POOLING.P)
            self.out_dim = 2048
        elif config.MODEL.POOLING.NAME == 'maxavg':
            self.globalpooling = pooling.MaxAvgPooling()
            self.out_dim = 4096
        else:
            raise KeyError("Invalid pooling: '{}'".format(config.MODEL.POOLING.NAME))

    def forward(self, x):
        x = self.base(x)
        x = self.globalpooling(x)
        return x.view(x.size(0), -1)


class HybridCNNViT(nn.Module):
    """Two-branch backbone: a CNN branch (ResNet50, identical conv trunk +
    pooling to models/img_resnet.py::ResNet50) and a Transformer branch
    (plain ViT-Base/16 via timm, CLS token). The two pooled features are
    CONCATENATED -- not projected to a smaller dim and added/gated -- then
    passed through a single shared BatchNorm1d. This is exactly the same
    trick the base repo already uses to build ResNet50's own 4096-d feature
    (torch.cat of max-pool + avg-pool, see
    models/utils/pooling.py::MaxAvgPooling); here the second "view" being
    concatenated is the ViT branch instead of a second pooling of the same
    conv map.

    forward(x) -> (B, FEATURE_DIM) is the ONLY contract, matching every
    other backbone in this repo: no projection bottleneck, no gate, no
    classifier-only representation that diverges from what test.py uses for
    cosine retrieval. The identity/clothes classifiers and CAL loss all act
    directly on this vector, and it is the exact same vector test.py uses
    for retrieval -- exactly like the plain ResNet50+CAL baseline. There is
    also a single optimizer group (no per-branch LR split): build_model()
    and main.py are untouched, so this backbone trains under the identical
    optimizer/scheduler code path as every other MODEL.NAME.

    dynamic_img_size=True makes timm interpolate the pretrained (224x224)
    position embeddings on the fly for rectangular person-crop inputs (e.g.
    384x192), which is the non-square positional-embedding interpolation
    TransReID itself implements by hand -- timm does it for us. Requires a
    reasonably recent timm (>=0.9); older versions will ignore or reject
    this kwarg.
    """
    def __init__(self, config, **kwargs):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "MODEL.NAME='hybrid_cnn_vit' requires the 'timm' package. Install it with `pip install timm`."
            ) from e
        _patch_resample_pos_embed_for_old_torch()

        self.cnn = _CNNBranchPooled(config)
        self.vit = timm.create_model(
            config.MODEL.VIT.PRETRAINED_MODEL,
            pretrained=config.MODEL.VIT.PRETRAINED,
            num_classes=0,
            dynamic_img_size=True,
        )

        self.feature_dim = self.cnn.out_dim + self.vit.num_features
        if self.feature_dim != config.MODEL.FEATURE_DIM:
            raise ValueError(
                "MODEL.FEATURE_DIM ({}) must equal cnn.out_dim + vit.num_features "
                "({} + {} = {}), since the two branches are concatenated rather than "
                "projected/added. Set MODEL.FEATURE_DIM: {}.".format(
                    config.MODEL.FEATURE_DIM, self.cnn.out_dim, self.vit.num_features,
                    self.feature_dim, self.feature_dim))

        self.bn = nn.BatchNorm1d(self.feature_dim)
        init.normal_(self.bn.weight.data, 1.0, 0.02)
        init.constant_(self.bn.bias.data, 0.0)

    def forward(self, x):
        f_cnn = self.cnn(x)
        f_vit = self.vit(x)
        f = torch.cat((f_cnn, f_vit), dim=1)
        f = self.bn(f)

        return f
