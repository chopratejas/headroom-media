"""headroom-media: prefix-cache-preserving OSS media layer for Headroom."""

from headroom_media.audit import MediaAudit, beacon_disabled_reason, simhash64
from headroom_media.image_opt import (
    DEFAULT_TARGET_EDGE,
    DUPLICATE_NOTE,
    PROVIDER_MAX_EDGE,
    TRANSFORM_VERSION,
    ImageOptReport,
    ImageTarget,
    estimate_image_tokens,
    fit_size,
    image_target,
    optimize_request_images,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_TARGET_EDGE",
    "DUPLICATE_NOTE",
    "PROVIDER_MAX_EDGE",
    "TRANSFORM_VERSION",
    "ImageOptReport",
    "ImageTarget",
    "MediaAudit",
    "__version__",
    "beacon_disabled_reason",
    "estimate_image_tokens",
    "fit_size",
    "image_target",
    "optimize_request_images",
    "simhash64",
]
