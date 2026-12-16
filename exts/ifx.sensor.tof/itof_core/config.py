# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

from __future__ import annotations
import dataclasses
import math
SPEED_OF_LIGHT_MPS = 299792458.0
WAVEFORMS = ('cosine', 'triangle', 'trapezoid')
DATA_READOUT_S = 0.001434
TAPS_PER_FREQUENCY = 4
TAP_COUNT = 2 * TAPS_PER_FREQUENCY
READOUT_COUNT = 1 + TAP_COUNT
STRAY_LIGHT_REF_EXPOSURE_S = 0.0002
_RTX_CALIBRATION = {'lum_to_photon': 7064.7, 'shot_noise_level': 0.193641, 'read_noise_level': 2.129823}
_TRANSIENT_CALIBRATION = {'lum_to_photon': 1293848.0, 'shot_noise_level': 0.193661, 'read_noise_level': 2.129728}
_CALIBRATION_BY_RENDER_MODE = {'rtx': _RTX_CALIBRATION, 'transient': _TRANSIENT_CALIBRATION}
AE_RAW_PHASE_OFFSET_RAD: dict[float, float] = {48192000.0: 2.336, 60240000.0: 2.122, 80320000.0: 1.782}

def ae_raw_phase_offset_rad(freq_hz: float) -> float:
    for f, offset in AE_RAW_PHASE_OFFSET_RAD.items():
        if abs(f - freq_hz) < 1000.0:
            return offset
    return 0.0

@dataclasses.dataclass
class ToFSensorConfig:
    width: int = 640
    height: int = 480
    supersample: int = 1
    grayscale_exp_s: float = 0.000128
    depth_exp_s: float = 0.0002
    idle_time_s: float = 0.0
    auto_exposure: bool = False
    auto_exposure_set_value: float = 1200.0
    auto_exposure_quantile: float = 0.95
    auto_exposure_min_s: float = 1e-06
    auto_exposure_freq_hz: float = 0.0
    mod_freq_0_hz: float = 60240000.0
    mod_freq_1_hz: float = 48192000.0
    waveform: str = 'cosine'
    trapezoid_rise: float = 0.25
    demod_contrast: float = 1.0
    lum_to_photon: float = 7064.7
    shot_noise_level: float = 0.193641
    read_noise_level: float = 2.129823
    row_binning: bool = True
    stray_light_dc: float = 1.61
    stray_light_grad_x: float = 3.03
    stray_light_grad_y: float = 0.43
    stray_light_scale: float = 0.0
    psf_sigma: float = 2.3
    adc_bits: int = 12
    depth_error_lut: str = ''

    def __post_init__(self) -> None:
        if self.waveform not in WAVEFORMS:
            raise ValueError(f'waveform must be one of {WAVEFORMS}, got {self.waveform!r}')
        if self.supersample < 1:
            raise ValueError('supersample must be >= 1')
        if self.row_binning and self.height % 2:
            raise ValueError('row_binning needs an even height')
        if self.mod_freq_0_hz <= 0.0:
            raise ValueError('mod_freq_0_hz must be positive')
        if self.mod_freq_1_hz < 0.0:
            raise ValueError('mod_freq_1_hz must be >= 0 (0 = single frequency)')
        if self.mod_freq_1_hz == self.mod_freq_0_hz:
            raise ValueError('modulation frequencies must differ (CRT unwrap needs a beat)')
        if self.stray_light_scale < 0.0:
            raise ValueError('stray_light_scale must be >= 0')
        if not 0.0 < self.auto_exposure_quantile <= 1.0:
            raise ValueError('auto_exposure_quantile must be in (0, 1]')
        if self.auto_exposure_set_value <= 0.0:
            raise ValueError('auto_exposure_set_value must be positive')
        if self.auto_exposure_min_s <= 0.0:
            raise ValueError('auto_exposure_min_s must be positive')
        if self.auto_exposure_freq_hz not in (0.0, self.mod_freq_0_hz, self.mod_freq_1_hz):
            raise ValueError('auto_exposure_freq_hz must be 0 or one of the modulation frequencies')

    @classmethod
    def for_render_mode(cls, render_mode: str, **overrides) -> 'ToFSensorConfig':
        calibration = _CALIBRATION_BY_RENDER_MODE.get(render_mode, _RTX_CALIBRATION)
        return cls(**{**calibration, **overrides})

    @property
    def stray_light_enabled(self) -> bool:
        return self.stray_light_scale != 0.0 and (self.stray_light_dc != 0.0 or self.stray_light_grad_x != 0.0 or self.stray_light_grad_y != 0.0)

    @property
    def adc_code_max(self) -> int:
        return (1 << self.adc_bits) - 1 if self.adc_bits > 0 else 0

    @property
    def adc_pedestal(self) -> int:
        return 1 << self.adc_bits - 1 if self.adc_bits > 0 else 0

    @property
    def row_factor(self) -> int:
        return 2 if self.row_binning else 1

    @property
    def raw_height(self) -> int:
        return self.height // self.row_factor

    @property
    def ss_resolution(self) -> tuple[int, int]:
        return (self.width * self.supersample, self.raw_height * self.supersample)

    @property
    def psf_sigma_ss(self) -> float:
        return self.psf_sigma * self.supersample

    @property
    def psf_sigma_ss_rows(self) -> float:
        return self.psf_sigma_ss / self.row_factor

    @property
    def single_frequency(self) -> bool:
        return self.mod_freq_1_hz == 0.0

    @property
    def n_freq(self) -> int:
        return 1 if self.single_frequency else 2

    @property
    def auto_exposure_group(self) -> int:
        f = self.auto_exposure_freq_hz
        return 1 if f != 0.0 and (not self.single_frequency) and (f == self.mod_freq_1_hz) else 0

    @property
    def auto_exposure_phase_offset_rad(self) -> float:
        f = (self.mod_freq_0_hz, self.mod_freq_1_hz)[self.auto_exposure_group]
        return ae_raw_phase_offset_rad(f)

    @property
    def tap_count(self) -> int:
        return TAPS_PER_FREQUENCY * self.n_freq

    @property
    def r_max(self) -> tuple[float, ...]:
        freqs = (self.mod_freq_0_hz, self.mod_freq_1_hz)[:self.n_freq]
        return tuple((SPEED_OF_LIGHT_MPS / (2.0 * f) for f in freqs))

    @property
    def r_beat(self) -> float:
        if self.single_frequency:
            return self.r_max[0]
        return SPEED_OF_LIGHT_MPS / (2.0 * abs(self.mod_freq_0_hz - self.mod_freq_1_hz))

    @property
    def l_fine(self) -> float:
        if self.single_frequency:
            return self.r_max[0]
        return SPEED_OF_LIGHT_MPS / (2.0 * (self.mod_freq_0_hz + self.mod_freq_1_hz))

    @property
    def m_beat(self) -> float:
        if self.single_frequency:
            return 1.0
        return (self.mod_freq_0_hz + self.mod_freq_1_hz) / abs(self.mod_freq_0_hz - self.mod_freq_1_hz)

    @property
    def crt_sign(self) -> float:
        if self.single_frequency:
            return 1.0
        return math.copysign(1.0, self.mod_freq_0_hz - self.mod_freq_1_hz)

    @property
    def frame_duration_s(self) -> float:
        return self.grayscale_exp_s + (1 + self.tap_count) * DATA_READOUT_S + self.tap_count * self.depth_exp_s + self.idle_time_s

    @property
    def frame_rate_hz(self) -> float:
        return 1.0 / self.frame_duration_s

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'ToFSensorConfig':
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in fields})

@dataclasses.dataclass(frozen=True)
class UseCase:
    name: str
    mod_freq_0_hz: float
    mod_freq_1_hz: float
    grayscale_exp_s: float
    depth_exp_s: float
    idle_time_s: float = 0.0
    frame_rate_hz: float = 0.0
    auto_exposure_freq_hz: float = 0.0
    description: str = ''

    def apply(self, config: 'ToFSensorConfig | None'=None) -> 'ToFSensorConfig':
        base = config if config is not None else ToFSensorConfig()
        out = dataclasses.replace(base, mod_freq_0_hz=self.mod_freq_0_hz, mod_freq_1_hz=self.mod_freq_1_hz, grayscale_exp_s=self.grayscale_exp_s, depth_exp_s=self.depth_exp_s, idle_time_s=self.idle_time_s, auto_exposure_freq_hz=self.auto_exposure_freq_hz)
        if self.frame_rate_hz > 0.0:
            out.idle_time_s = 0.0
            slack = 1.0 / self.frame_rate_hz - out.frame_duration_s
            if slack < 0.0:
                raise ValueError(f'{self.name}: exposures need {out.frame_duration_s * 1000.0:.2f} ms, longer than one {self.frame_rate_hz:g} fps frame')
            out.idle_time_s = slack
        return out
USE_CASES: dict[str, UseCase] = {uc.name: uc for uc in (UseCase(name='Long_Range_30FPS', mod_freq_0_hz=60240000.0, mod_freq_1_hz=48192000.0, grayscale_exp_s=0.000128, depth_exp_s=0.0002, frame_rate_hz=30.0, description='Real camera mode. Beat 12.048 MHz -> 12.44 m unambiguous.'), UseCase(name='Long_Range_5FPS', mod_freq_0_hz=60240000.0, mod_freq_1_hz=48192000.0, grayscale_exp_s=0.000128, depth_exp_s=0.0012, frame_rate_hz=5.0, description='Long range, long exposure. Beat 12.048 MHz -> 12.44 m unambiguous.'), UseCase(name='Mid_Range_30FPS', mod_freq_0_hz=60240000.0, mod_freq_1_hz=80320000.0, grayscale_exp_s=0.000128, depth_exp_s=0.0002, frame_rate_hz=30.0, auto_exposure_freq_hz=80320000.0, description='Beat 20.08 MHz -> 7.47 m unambiguous.'), UseCase(name='Mid_Range_5FPS', mod_freq_0_hz=60240000.0, mod_freq_1_hz=80320000.0, grayscale_exp_s=0.000128, depth_exp_s=0.0012, frame_rate_hz=5.0, auto_exposure_freq_hz=80320000.0, description='Mid range, long exposure. Beat 20.08 MHz -> 7.47 m unambiguous.'), UseCase(name='Short_Range_60FPS', mod_freq_0_hz=48192000.0, mod_freq_1_hz=0.0, grayscale_exp_s=0.000128, depth_exp_s=0.0002, frame_rate_hz=60.0, description='Single frequency, 4 taps. 48.192 MHz -> 3.11 m unambiguous.'))}
DEFAULT_USE_CASE = 'Long_Range_30FPS'
