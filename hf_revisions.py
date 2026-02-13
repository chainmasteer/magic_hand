"""
Pinned HuggingFace model revisions for reproducibility.

All external HuggingFace models/repos are pinned to specific commit hashes
to ensure reproducible builds as required by competition rules.
"""

HF_MODEL_REVISIONS: dict[str, str] = {
    "tao-hunter/TRELLIS.2-4B": "2ecd3b2e24efbee2ff2b5ef701e10cd01c25695d",
    "microsoft/TRELLIS-image-large": "25e0d31ffbebe4b5a97464dd851910efc3002d96",
    "tao-hunter/dinov3-vitl16-pretrain-lvd1689m": "6e2656090657dde585d729b060a1bfb8baf2182d",
    "ZhengPeng7/BiRefNet": "26e7919b869d089e5096e898c0492898f935604c",
    "Qwen/Qwen-Image-Edit-2511": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
    "lightx2v/Qwen-Image-Edit-2511-Lightning": "d74eba145674fd7e31b949324e148e21e7118abd",
}


def get_revision(repo_id: str) -> str | None:
    """Look up the pinned revision for a HuggingFace repo."""
    return HF_MODEL_REVISIONS.get(repo_id)
