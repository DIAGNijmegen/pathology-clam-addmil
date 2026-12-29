import torch
import timm

class TimmCNNEncoder(torch.nn.Module):
    def __init__(self, model_name: str = 'resnet50.tv_in1k', 
                 kwargs: dict = {'features_only': True, 'out_indices': (3,), 'pretrained': True, 'num_classes': 0}, 
                 pool: bool = True):
        super().__init__()
        assert kwargs.get('pretrained', False), 'only pretrained models are supported'
        self.model = timm.create_model(model_name, **kwargs)
        self.model_name = model_name
        if pool:
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
        else:
            self.pool = None
    
    def forward(self, x):
        out = self.model(x)
        if isinstance(out, list):
            assert len(out) == 1
            out = out[0]
        if self.pool:
            out = self.pool(out).squeeze(-1).squeeze(-1)
        return out


class Virchow2Encoder(torch.nn.Module):
    """
    Virchow2 tile encoder, matching slide2vec's Virchow2 wrapper:
      - mode 'cls'  : class token only               -> 1280-d
      - mode 'full' : [class token, mean patch token] -> 2560-d
    The ViT output has 1 class token, 4 register tokens (1-4, ignored) and
    256 patch tokens (5:).
    Weights: if VIRCHOW2_CKPT_PATH is set, the architecture is built locally and
    that state dict is loaded (works offline); otherwise they are pulled from the
    gated HF repo hf-hub:paige-ai/Virchow2 (needs HF login / HF_TOKEN).
    """
    def __init__(self, mode: str = 'full', ckpt_path: str = None):
        super().__init__()
        assert mode in ('cls', 'full'), 'mode must be "cls" or "full"'
        self.mode = mode
        self.features_dim = 2560 if mode == 'full' else 1280
        if ckpt_path:
            self.model = timm.create_model('vit_huge_patch14_224', pretrained=False,
                                           img_size=224, init_values=1e-5, num_classes=0,
                                           mlp_ratio=5.3375, reg_tokens=4, global_pool='',
                                           dynamic_img_size=True,
                                           mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
            self.model.load_state_dict(torch.load(ckpt_path, map_location='cpu'), strict=True)
        else:
            self.model = timm.create_model('hf-hub:paige-ai/Virchow2', pretrained=True,
                                           mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)

    def forward(self, x):
        output = self.model(x)               # B x 261 x 1280
        class_token = output[:, 0]           # B x 1280
        if self.mode == 'cls':
            return class_token
        patch_tokens = output[:, 5:]         # B x 256 x 1280 (skip 4 register tokens)
        return torch.cat([class_token, patch_tokens.mean(1)], dim=-1)  # B x 2560