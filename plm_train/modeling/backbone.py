import torch
import torch.nn as nn

import esm
from esm.model.esm2 import ESM2


# Architecture dimensions for randomly initialized ESM2 backbones.
ESM2_CONFIGS = {
    "esm2_t6_8M_UR50D": dict(num_layers=6, embed_dim=320, attention_heads=20),
    "esm2_t12_35M_UR50D": dict(num_layers=12, embed_dim=480, attention_heads=20),
    "esm2_t30_150M_UR50D": dict(num_layers=30, embed_dim=640, attention_heads=20),
    "esm2_t33_650M_UR50D": dict(num_layers=33, embed_dim=1280, attention_heads=20),
    "esm2_t36_3B_UR50D": dict(num_layers=36, embed_dim=2560, attention_heads=40),
    "esm2_t48_15B_UR50D": dict(num_layers=48, embed_dim=5120, attention_heads=40),
}


class ESMBackbone(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        if getattr(args, "from_scratch", False):
            if args.backbone not in ESM2_CONFIGS:
                raise ValueError(f"Unsupported --from_scratch backbone: {args.backbone}")
            self.backbone = ESM2(**ESM2_CONFIGS[args.backbone], alphabet="ESM-1b", token_dropout=True)
            self.alphabet = self.backbone.alphabet
        else:
            self.backbone, self.alphabet = getattr(esm.pretrained, args.backbone)()

        self.num_layers = len(self.backbone.layers)
        self.hdim = self.backbone.lm_head.dense.weight.shape[1]

        if args.freeze_at > 0:
            self.backbone.embed_tokens.requires_grad_(False)
            for i, layer in enumerate(self.backbone.layers):
                if i < args.freeze_at:
                    layer.requires_grad_(False)

        ## avoid distributed issues
        self.backbone.contact_head.requires_grad_(False)

    def get_alphabet(self):
        return 'esm', self.alphabet

    def forward(self, x, batch, remove_start_end=True):
        x = self.backbone(x, repr_layers=[self.num_layers])['representations'][self.num_layers]
        if len(x.shape) == 4:  # remove MSAs
            x = x[:,0]
        if remove_start_end:
            x = x[:, 1:-1]  # remove SOS and EOS tokens
        ret = {'bb_feat': x}
        return ret

def create_backbone(args):
    if 'esm' in args.backbone.lower():
        backbone = ESMBackbone(args)
    else:
        assert False, f'unknown backbone type {args.backbone}'
    return backbone
