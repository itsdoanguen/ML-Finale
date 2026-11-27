# === CELL 3: XÂY DỰNG KIẾN TRÚC DENSENET-121 TỪ ĐẦU (KHÔNG PRETRAINED) ===
from collections import OrderedDict
import torch
import torch.nn as nn


class _DenseLayer(nn.Module):
    """Bottleneck DenseLayer: BN-ReLU-Conv(1x1) -> BN-ReLU-Conv(3x3) rồi concat với input."""

    def __init__(self, num_input_features: int, growth_rate: int, bn_size: int = 4, drop_rate: float = 0.0):
        super().__init__()
        inter_features = bn_size * growth_rate
        self.norm1 = nn.BatchNorm2d(num_input_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(num_input_features, inter_features, kernel_size=1, stride=1, bias=False)

        self.norm2 = nn.BatchNorm2d(inter_features)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(inter_features, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)
        self.dropout = nn.Dropout2d(p=drop_rate) if drop_rate > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.relu1(self.norm1(x)))
        out = self.conv2(self.relu2(self.norm2(out)))
        if self.dropout is not None:
            out = self.dropout(out)
        return torch.cat([x, out], dim=1)


class _DenseBlock(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int, bn_size: int = 4, drop_rate: float = 0.0):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(
                _DenseLayer(
                    num_input_features + i * growth_rate,
                    growth_rate=growth_rate,
                    bn_size=bn_size,
                    drop_rate=drop_rate,
                )
            )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Transition(nn.Module):
    """Giảm một nửa số kênh (compression=0.5) và giảm 2x kích thước không gian."""

    def __init__(self, num_input_features: int, num_output_features: int):
        super().__init__()
        self.norm = nn.BatchNorm2d(num_input_features)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(num_input_features, num_output_features, kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(self.relu(self.norm(x)))
        return self.pool(x)


class DenseNetFromScratch(nn.Module):
    """DenseNet-121 tùy biến stem 3x3 stride=2 phù hợp ảnh 128x128, khởi tạo Kaiming."""

    def __init__(
        self,
        growth_rate: int = 32,
        block_config: tuple[int, int, int, int] = (6, 12, 24, 16),
        num_init_features: int = 64,
        bn_size: int = 4,
        drop_rate: float = 0.0,
        classifier_dropout: float = 0.3,
        num_classes: int = 3,
    ):
        super().__init__()

        # Stem 3x3 stride=2 giữ độ phân giải tốt hơn 7x7+maxpool trên ảnh 128x128
        self.features = nn.Sequential(
            OrderedDict([
                ("conv0", nn.Conv2d(3, num_init_features, kernel_size=3, stride=2, padding=1, bias=False)),
                ("norm0", nn.BatchNorm2d(num_init_features)),
                ("relu0", nn.ReLU(inplace=True)),
            ])
        )

        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock(
                num_layers=num_layers,
                num_input_features=num_features,
                growth_rate=growth_rate,
                bn_size=bn_size,
                drop_rate=drop_rate,
            )
            self.features.add_module(f"denseblock{i + 1}", block)
            num_features += num_layers * growth_rate

            if i != len(block_config) - 1:
                out_features = num_features // 2
                trans = _Transition(num_input_features=num_features, num_output_features=out_features)
                self.features.add_module(f"transition{i + 1}", trans)
                num_features = out_features

        self.features.add_module("norm5", nn.BatchNorm2d(num_features))
        self.features.add_module("relu5", nn.ReLU(inplace=True))

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=classifier_dropout),
            nn.Linear(num_features, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)


def build_densenet121(num_classes: int = 3, dropout: float = 0.3) -> DenseNetFromScratch:
    return DenseNetFromScratch(
        growth_rate=32,
        block_config=(6, 12, 24, 16),
        num_init_features=64,
        bn_size=4,
        drop_rate=0.0,
        classifier_dropout=dropout,
        num_classes=num_classes,
    )


model = build_densenet121(num_classes=NUM_CLASSES, dropout=DROPOUT_RATE).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("DenseNet-121 (From Scratch - NO Pretrained):")
print(f" - Total parameters    : {total_params:,}")
print(f" - Trainable parameters: {trainable_params:,}")

with torch.no_grad():
    dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    out = model(dummy)
    print(" - Dummy forward shape :", tuple(out.shape))
