from ._rep_dw_pw import RepDWPW
from ._wfdmamba_blocks import WaveletSSM
from .wfdmamba import WFDMamba


class WFDMambaWTConv(WFDMamba):
    """WFDMamba with a Rep-DW + PW convolution in each wavelet LL path."""

    def __init__(
        self,
        num_classes: int,
        *,
        stage_depths: tuple[int, int, int] | list[int] = (1, 1, 1),
    ) -> None:
        super().__init__(num_classes, stage_depths=stage_depths)
        wavelets = [layer for layer in self.modules() if isinstance(layer, WaveletSSM)]
        for wavelet in wavelets:
            wavelet.scan = RepDWPW(wavelet.channels)
