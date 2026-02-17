from __future__ import annotations

from typing import Any, List, Sequence, Tuple, Union

try:
    from torch import nn
except Exception:  # pragma: no cover - optional dependency for scaffolding
    nn = None


def _require_torch() -> None:
    if nn is None:
        raise RuntimeError("torch is required for Method A models")


def _conv_layers_for(kernel_size: int, input_size: int = 28) -> Tuple[int, int]:
    size = input_size
    layers = 0
    while size >= kernel_size:
        size = size - (kernel_size - 1)
        layers += 1
    if layers == 0:
        raise ValueError("kernel_size is too large for input_size")
    return layers, size


def _expand_channels(channels: Union[int, Sequence[int]], num_layers: int) -> List[int]:
    if isinstance(channels, int):
        if channels <= 0:
            raise ValueError("channels must be > 0")
        return [channels] * num_layers
    expanded = list(int(c) for c in channels)
    if len(expanded) != num_layers:
        raise ValueError("channels sequence length must match number of layers")
    if any(c <= 0 for c in expanded):
        raise ValueError("channels must be > 0")
    return expanded


if nn is not None:

    class _BaseModel(nn.Module):
        kernel_size: int

        def __init__(
            self,
            kernel_size: int,
            num_classes: int = 10,
            channels: Union[int, Sequence[int]] = 32,
            input_size: int = 28,
        ) -> None:
            super().__init__()
            self.kernel_size = kernel_size
            self.num_classes = num_classes
            layers, final_size = _conv_layers_for(kernel_size, input_size)
            channel_list = _expand_channels(channels, layers)

            conv_blocks: List[nn.Module] = []
            in_ch = 1
            for out_ch in channel_list:
                conv_blocks.append(
                    nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, bias=False)
                )
                conv_blocks.append(nn.BatchNorm2d(out_ch))
                conv_blocks.append(nn.ReLU(inplace=True))
                in_ch = out_ch
            self.features = nn.Sequential(*conv_blocks)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_ch * final_size * final_size, num_classes, bias=True),
                nn.BatchNorm1d(num_classes),
            )

        def forward(self, x: Any) -> Any:
            x = self.features(x)
            return self.classifier(x)


    class ModelM3(_BaseModel):
        kernel_size = 3

        def __init__(
            self,
            num_classes: int = 10,
            channels: Union[int, Sequence[int]] = 32,
            input_size: int = 28,
        ) -> None:
            super().__init__(
                kernel_size=self.kernel_size,
                num_classes=num_classes,
                channels=channels,
                input_size=input_size,
            )


    class ModelM5(_BaseModel):
        kernel_size = 5

        def __init__(
            self,
            num_classes: int = 10,
            channels: Union[int, Sequence[int]] = 32,
            input_size: int = 28,
        ) -> None:
            super().__init__(
                kernel_size=self.kernel_size,
                num_classes=num_classes,
                channels=channels,
                input_size=input_size,
            )


    class ModelM7(_BaseModel):
        kernel_size = 7

        def __init__(
            self,
            num_classes: int = 10,
            channels: Union[int, Sequence[int]] = 32,
            input_size: int = 28,
        ) -> None:
            super().__init__(
                kernel_size=self.kernel_size,
                num_classes=num_classes,
                channels=channels,
                input_size=input_size,
            )

else:

    class _BaseModel:  # pragma: no cover - torch missing
        kernel_size: int

        def __init__(
            self,
            kernel_size: int,
            num_classes: int = 10,
            channels: Union[int, Sequence[int]] = 32,
            input_size: int = 28,
        ) -> None:
            _require_torch()

        def forward(self, x: Any) -> Any:
            _require_torch()


    class ModelM3(_BaseModel):
        kernel_size = 3


    class ModelM5(_BaseModel):
        kernel_size = 5


    class ModelM7(_BaseModel):
        kernel_size = 7


def build_model(
    kernel_size: int,
    num_classes: int = 10,
    channels: Union[int, Sequence[int]] = 32,
    input_size: int = 28,
) -> _BaseModel:
    """Factory for Method A models by kernel size."""

    if kernel_size == 3:
        return ModelM3(num_classes=num_classes, channels=channels, input_size=input_size)
    if kernel_size == 5:
        return ModelM5(num_classes=num_classes, channels=channels, input_size=input_size)
    if kernel_size == 7:
        return ModelM7(num_classes=num_classes, channels=channels, input_size=input_size)
    raise ValueError("kernel_size must be one of {3, 5, 7}")
