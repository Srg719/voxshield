"""VoxShield — Privacy-First Adaptive Real-Time DSP Voice Anonymizer."""

from .config import AnonymizerConfig, PRESETS, PerformanceTier, get_preset
from .dsp import RealTimeAnonymizer
from .system_profiler import AdaptiveSystemReport, analyze_system, apply_tier_to_config

__version__ = "0.2.0"
__all__ = [
    "AdaptiveSystemReport",
    "AnonymizerConfig",
    "PRESETS",
    "PerformanceTier",
    "RealTimeAnonymizer",
    "analyze_system",
    "apply_tier_to_config",
    "get_preset",
    "__version__",
]
