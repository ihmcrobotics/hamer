"""The networks of HaMeR. The names of the parts are those in the released weights."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, DEPTH, HEADS = 1280, 32, 16             # image network, ViT-H
TOKEN, LAYERS, TOKEN_HEADS, HEAD_SIZE = 1024, 6, 8, 64  # the part that reads the hand from it


def _heads(x, count):
    batch, length, size = x.shape
    return x.view(batch, length, count, size // count).transpose(1, 2)


def _attention(query, key, value):
    return F.scaled_dot_product_attention(query, key, value).transpose(1, 2).flatten(2)


class ImageAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return self.proj(_attention(*(_heads(part, HEADS) for part in self.qkv(x).chunk(3, dim=-1))))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, 4 * WIDTH)
        self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class ImageBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = ImageAttention()
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = Mlp()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, WIDTH, kernel_size=16, stride=16, padding=2)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.pos_embed = nn.Parameter(torch.zeros(1, 16 * 12 + 1, WIDTH))
        self.blocks = nn.ModuleList(ImageBlock() for _ in range(DEPTH))
        self.last_norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed(x) + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        for block in self.blocks:
            x = block(x)
        return self.last_norm(x)


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_qkv = nn.Linear(TOKEN, 3 * TOKEN_HEADS * HEAD_SIZE, bias=False)
        self.to_out = nn.Sequential(nn.Linear(TOKEN_HEADS * HEAD_SIZE, TOKEN))

    def forward(self, x, _image):
        return self.to_out(_attention(*(_heads(part, TOKEN_HEADS) for part in self.to_qkv(x).chunk(3, dim=-1))))


class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_kv = nn.Linear(WIDTH, 2 * TOKEN_HEADS * HEAD_SIZE, bias=False)
        self.to_q = nn.Linear(TOKEN, TOKEN_HEADS * HEAD_SIZE, bias=False)
        self.to_out = nn.Sequential(nn.Linear(TOKEN_HEADS * HEAD_SIZE, TOKEN))

    def forward(self, x, image):
        key, value = (_heads(part, TOKEN_HEADS) for part in self.to_kv(image).chunk(2, dim=-1))
        return self.to_out(_attention(_heads(self.to_q(x), TOKEN_HEADS), key, value))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(TOKEN, TOKEN), nn.GELU(), nn.Identity(), nn.Linear(TOKEN, TOKEN))

    def forward(self, x, _image):
        return self.net(x)


class PreNorm(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.norm = nn.LayerNorm(TOKEN)
        self.fn = fn

    def forward(self, x, image):
        return x + self.fn(self.norm(x), image)


class Layers(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList(PreNorm(part()) for part in (SelfAttention, CrossAttention, FeedForward)) for _ in range(LAYERS))

    def forward(self, x, image):
        for layer in self.layers:
            for part in layer:
                x = part(x, image)
        return x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_token_embedding = nn.Linear(1, TOKEN)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, TOKEN))
        self.transformer = Layers()

    def forward(self, image):
        token = self.to_token_embedding(image.new_zeros(len(image), 1, 1)) + self.pos_embedding
        return self.transformer(token, image)[:, 0]


class HandHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = Decoder()
        self.decpose = nn.Linear(TOKEN, 96)
        self.decshape = nn.Linear(TOKEN, 10)
        self.deccam = nn.Linear(TOKEN, 3)
        for name, size in (("init_hand_pose", 96), ("init_betas", 10), ("init_cam", 3)):
            self.register_buffer(name, torch.zeros(1, size))

    def forward(self, image):
        token = self.transformer(image)
        return (self.decpose(token) + self.init_hand_pose, self.decshape(token) + self.init_betas,
                self.deccam(token) + self.init_cam)


class Hamer(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.mano_head = HandHead()

    def forward(self, crops):
        """Crops of 256 x 256 pixels -> (batch x 16 rotations in 6 numbers, shape, camera of the crop)"""
        return self.mano_head(self.backbone(crops[:, :, :, 32:-32]))
