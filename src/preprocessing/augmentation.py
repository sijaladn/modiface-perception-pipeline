"""
Configurable image augmentation pipeline for face perception dataset.
Provides safe, conservative augmentations suitable for small datasets.
"""

from typing import Dict, Optional, Tuple, Callable, Any
import random
import math

# Attempt to import PIL and torchvision, provide fallbacks
try:
    from PIL import Image, ImageEnhance, ImageFilter
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
    import torch
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False


# Default augmentation configuration (conservative for faces)
DEFAULT_CONFIG = {
    "enabled": True,
    # Crop: small scale jitter, center-biased
    "random_resized_crop": {
        "enabled": True,
        "scale": (0.9, 1.0),  # 90-100% of original
        "ratio": (0.95, 1.05),  # Nearly square
    },
    # Rotation: very small, faces should stay upright
    "rotation": {
        "enabled": True,
        "degrees": 5,  # ±5 degrees max
    },
    # Brightness/contrast: mild to not affect perceived makeup colors
    "color_jitter": {
        "enabled": True,
        "brightness": 0.05,  # ±5%
        "contrast": 0.05,
        "saturation": 0.0,  # Disabled: would affect makeup colors
        "hue": 0.0,  # Disabled: would affect skin/makeup tones
    },
    # Gaussian blur: occasional, mild
    "gaussian_blur": {
        "enabled": True,
        "probability": 0.1,  # 10% of images
        "kernel_size": 3,
        "sigma": (0.1, 0.5),
    },
    # Gaussian noise: occasional, subtle
    "gaussian_noise": {
        "enabled": True,
        "probability": 0.1,
        "std": 0.01,  # Very subtle
    },
    # Horizontal flip: disabled by default (can affect symmetry perception)
    "horizontal_flip": {
        "enabled": False,
        "probability": 0.5,
    },
}


class AugmentationPipeline:
    """
    Configurable image augmentation pipeline.
    
    Designed for face perception datasets with conservative defaults
    that preserve important features like makeup colors and facial structure.
    
    Usage:
        # Training with augmentation
        aug = AugmentationPipeline(config=DEFAULT_CONFIG)
        train_transform = aug.get_transform()
        
        # Validation/test without augmentation
        aug = AugmentationPipeline(config={"enabled": False})
        val_transform = aug.get_transform()  # Returns identity
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize augmentation pipeline.
        
        Args:
            config: Augmentation configuration dict. Uses DEFAULT_CONFIG if None.
        """
        self.config = config if config is not None else DEFAULT_CONFIG.copy()
        self.enabled = self.config.get("enabled", True)
    
    def get_pil_transform(self) -> Callable:
        """
        Get PIL-based transform function.
        
        Returns:
            Callable that takes PIL Image and returns augmented PIL Image
        """
        if not HAS_PIL:
            raise ImportError("PIL is required for augmentations. Install with: pip install Pillow")
        
        def transform(img: 'Image.Image') -> 'Image.Image':
            if not self.enabled:
                return img
            
            # Random resized crop
            crop_cfg = self.config.get("random_resized_crop", {})
            if crop_cfg.get("enabled", False):
                scale = crop_cfg.get("scale", (0.9, 1.0))
                ratio = crop_cfg.get("ratio", (0.95, 1.05))
                
                w, h = img.size
                area = w * h
                
                for _ in range(10):  # Try up to 10 times
                    target_area = random.uniform(scale[0], scale[1]) * area
                    aspect_ratio = random.uniform(ratio[0], ratio[1])
                    
                    new_w = int(round(math.sqrt(target_area * aspect_ratio)))
                    new_h = int(round(math.sqrt(target_area / aspect_ratio)))
                    
                    if new_w <= w and new_h <= h:
                        x = random.randint(0, w - new_w)
                        y = random.randint(0, h - new_h)
                        img = img.crop((x, y, x + new_w, y + new_h))
                        img = img.resize((w, h), Image.BILINEAR)
                        break
            
            # Rotation
            rot_cfg = self.config.get("rotation", {})
            if rot_cfg.get("enabled", False):
                degrees = rot_cfg.get("degrees", 5)
                angle = random.uniform(-degrees, degrees)
                img = img.rotate(angle, resample=Image.BILINEAR, expand=False)
            
            # Color jitter
            color_cfg = self.config.get("color_jitter", {})
            if color_cfg.get("enabled", False):
                brightness = color_cfg.get("brightness", 0.05)
                if brightness > 0:
                    factor = random.uniform(1 - brightness, 1 + brightness)
                    enhancer = ImageEnhance.Brightness(img)
                    img = enhancer.enhance(factor)
                
                contrast = color_cfg.get("contrast", 0.05)
                if contrast > 0:
                    factor = random.uniform(1 - contrast, 1 + contrast)
                    enhancer = ImageEnhance.Contrast(img)
                    img = enhancer.enhance(factor)
            
            # Gaussian blur
            blur_cfg = self.config.get("gaussian_blur", {})
            if blur_cfg.get("enabled", False):
                if random.random() < blur_cfg.get("probability", 0.1):
                    radius = random.uniform(*blur_cfg.get("sigma", (0.1, 0.5)))
                    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
            
            # Horizontal flip
            flip_cfg = self.config.get("horizontal_flip", {})
            if flip_cfg.get("enabled", False):
                if random.random() < flip_cfg.get("probability", 0.5):
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
            
            return img
        
        return transform
    
    def get_torchvision_transform(self) -> 'T.Compose':
        """
        Get torchvision-based transform composition.
        
        Returns:
            torchvision.transforms.Compose object
        """
        if not HAS_TORCHVISION:
            raise ImportError("torchvision is required. Install with: pip install torchvision")
        
        transforms = []
        
        if not self.enabled:
            # Return identity transform
            return T.Compose([T.Lambda(lambda x: x)])
        
        # Random resized crop
        crop_cfg = self.config.get("random_resized_crop", {})
        if crop_cfg.get("enabled", False):
            # Note: size must be provided; will use input size at runtime
            # Using lambda to defer size determination
            scale = crop_cfg.get("scale", (0.9, 1.0))
            ratio = crop_cfg.get("ratio", (0.95, 1.05))
            transforms.append(T.RandomResizedCrop(
                size=224,  # Default size, should be overridden
                scale=scale,
                ratio=ratio,
                interpolation=T.InterpolationMode.BILINEAR,
            ))
        
        # Rotation
        rot_cfg = self.config.get("rotation", {})
        if rot_cfg.get("enabled", False):
            degrees = rot_cfg.get("degrees", 5)
            transforms.append(T.RandomRotation(
                degrees=degrees,
                interpolation=T.InterpolationMode.BILINEAR,
            ))
        
        # Color jitter
        color_cfg = self.config.get("color_jitter", {})
        if color_cfg.get("enabled", False):
            transforms.append(T.ColorJitter(
                brightness=color_cfg.get("brightness", 0.05),
                contrast=color_cfg.get("contrast", 0.05),
                saturation=color_cfg.get("saturation", 0.0),
                hue=color_cfg.get("hue", 0.0),
            ))
        
        # Gaussian blur
        blur_cfg = self.config.get("gaussian_blur", {})
        if blur_cfg.get("enabled", False):
            transforms.append(T.RandomApply([
                T.GaussianBlur(
                    kernel_size=blur_cfg.get("kernel_size", 3),
                    sigma=blur_cfg.get("sigma", (0.1, 0.5)),
                )
            ], p=blur_cfg.get("probability", 0.1)))
        
        # Horizontal flip
        flip_cfg = self.config.get("horizontal_flip", {})
        if flip_cfg.get("enabled", False):
            transforms.append(T.RandomHorizontalFlip(
                p=flip_cfg.get("probability", 0.5)
            ))
        
        if len(transforms) == 0:
            transforms.append(T.Lambda(lambda x: x))
        
        return T.Compose(transforms)
    
    def get_transform(self, backend: str = "pil") -> Callable:
        """
        Get augmentation transform for specified backend.
        
        Args:
            backend: "pil" or "torchvision"
            
        Returns:
            Transform callable
        """
        if backend == "pil":
            return self.get_pil_transform()
        elif backend == "torchvision":
            return self.get_torchvision_transform()
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'pil' or 'torchvision'")


def get_augmentation_pipeline(
    enabled: bool = True,
    is_training: bool = True,
    config: Optional[Dict] = None,
) -> AugmentationPipeline:
    """
    Factory function to create augmentation pipeline.
    
    Args:
        enabled: Master switch for augmentations
        is_training: If False, returns disabled pipeline (for val/test)
        config: Custom configuration dict
        
    Returns:
        AugmentationPipeline instance
    """
    if config is None:
        config = DEFAULT_CONFIG.copy()
    
    # Disable for validation/test
    if not is_training:
        config["enabled"] = False
    elif not enabled:
        config["enabled"] = False
    
    return AugmentationPipeline(config)


# Export configuration for documentation
AUGMENTATION_CONFIG_DOCUMENTATION = """
# Augmentation Configuration

## Structure
The configuration is a dictionary with the following structure:

```python
{
    "enabled": bool,  # Master switch
    "random_resized_crop": {
        "enabled": bool,
        "scale": (float, float),  # Min/max scale relative to original
        "ratio": (float, float),  # Min/max aspect ratio
    },
    "rotation": {
        "enabled": bool,
        "degrees": float,  # Max rotation in degrees (±)
    },
    "color_jitter": {
        "enabled": bool,
        "brightness": float,  # Max brightness change (±)
        "contrast": float,
        "saturation": float,  # Set to 0 for faces
        "hue": float,  # Set to 0 for faces
    },
    "gaussian_blur": {
        "enabled": bool,
        "probability": float,  # Probability of applying
        "kernel_size": int,  # Must be odd
        "sigma": (float, float),  # Range for sigma
    },
    "gaussian_noise": {
        "enabled": bool,
        "probability": float,
        "std": float,  # Standard deviation of noise
    },
    "horizontal_flip": {
        "enabled": bool,  # Disabled by default for faces
        "probability": float,
    },
}
```

## Recommendations for Face Perception Datasets

1. **Keep saturation and hue at 0**: These would change perceived makeup colors
2. **Use small rotation (±5°)**: Faces should remain upright
3. **Conservative crop (0.9-1.0 scale)**: Don't lose facial features
4. **Disable horizontal flip**: Can affect symmetry perception (enable if acceptable)
5. **Mild brightness/contrast (±5%)**: Preserve lighting perception
"""
