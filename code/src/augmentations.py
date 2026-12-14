"""
Exact training-time data augmentation pipelines used in:
  1) Phase-3 Corruption-Aware Training (`robustness_augmentation`, tf.case)
  2) Phase-4 Augmentation-Strength Ablation (`A1 Light`, `A2 Moderate`, `A3 Strong`)

Extracted verbatim in behavior and parameters from `nutrition_robustness_research (1).ipynb`
(Cells 14, 76, 82, 87, 89).
"""

import tensorflow as tf


# ---------------------------------------------------------------------------
# Phase-3 Mutually-Exclusive Stochastic Corruption-Aware Policy (Cell 14)
# ---------------------------------------------------------------------------

def aug_resolution(image: tf.Tensor) -> tf.Tensor:
    """Downscale area-wise to a randomly sampled resolution, then bilinearly upsample to 224x224."""
    sizes = tf.constant([56, 72, 96, 112, 144], dtype=tf.int32)
    index = tf.random.uniform([], 0, tf.shape(sizes)[0], dtype=tf.int32)
    size = sizes[index]
    image = tf.image.resize(image, [size, size], method="area")
    image = tf.image.resize(image, [224, 224], method="bilinear")
    return image


def aug_blur(image: tf.Tensor) -> tf.Tensor:
    """Apply separable 7x7 Gaussian blur with sigma ~ U(0.5, 1.8)."""
    sigma = tf.random.uniform([], 0.5, 1.8)
    radius = 3
    x = tf.range(-radius, radius + 1, dtype=tf.float32)
    kernel = tf.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / tf.reduce_sum(kernel)

    channels = tf.shape(image)[-1]
    kernel_x = tf.tile(tf.reshape(kernel, [1, 7, 1, 1]), [1, 1, channels, 1])
    kernel_y = tf.tile(tf.reshape(kernel, [7, 1, 1, 1]), [1, 1, channels, 1])

    image4d = tf.expand_dims(image, 0)
    image4d = tf.nn.depthwise_conv2d(image4d, kernel_x, strides=[1, 1, 1, 1], padding="SAME")
    image4d = tf.nn.depthwise_conv2d(image4d, kernel_y, strides=[1, 1, 1, 1], padding="SAME")
    return tf.squeeze(image4d, axis=0)


def aug_noise(image: tf.Tensor) -> tf.Tensor:
    """Add zero-mean Gaussian noise with stddev ~ U(3.0, 15.0) on [0, 255] scale."""
    stddev = tf.random.uniform([], 3.0, 15.0)
    noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=stddev, dtype=tf.float32)
    return image + noise


def aug_brightness(image: tf.Tensor) -> tf.Tensor:
    """Scale pixel intensities by factor ~ U(0.70, 1.30)."""
    factor = tf.random.uniform([], 0.70, 1.30)
    return image * factor


def aug_contrast(image: tf.Tensor) -> tf.Tensor:
    """Adjust image contrast with factor ~ U(0.60, 1.40)."""
    factor = tf.random.uniform([], 0.60, 1.40)
    return tf.image.adjust_contrast(image, factor)


def robustness_augmentation(image: tf.Tensor) -> tf.Tensor:
    """
    Phase-3 mutually-exclusive stochastic corruption-aware augmentation (`tf.case`).

    Selection probabilities:
      - 30%: Identity (clean image)
      - 20%: Resolution downscale ({56, 72, 96, 112, 144} -> 224)
      - 20%: Gaussian blur (7x7 separable, sigma ~ U(0.5, 1.8))
      - 10%: Gaussian noise (sigma ~ U(3.0, 15.0) on [0, 255])
      - 10%: Brightness scaling (factor ~ U(0.70, 1.30))
      - 10%: Contrast adjustment (factor ~ U(0.60, 1.40))
    """
    image = tf.cast(image, tf.float32)
    p = tf.random.uniform([])
    image = tf.case(
        [
            (p < 0.30, lambda: image),
            (p < 0.50, lambda: aug_resolution(image)),
            (p < 0.70, lambda: aug_blur(image)),
            (p < 0.80, lambda: aug_noise(image)),
            (p < 0.90, lambda: aug_brightness(image)),
        ],
        default=lambda: aug_contrast(image),
        exclusive=False,
    )
    image = tf.clip_by_value(image, 0.0, 255.0)
    image = tf.ensure_shape(image, [224, 224, 3])
    return image


# ---------------------------------------------------------------------------
# Phase-4 Compositional Augmentation-Strength Ablation Policies (Cells 82, 87, 89)
# ---------------------------------------------------------------------------

ABLATION_CONFIGS = {
    "light": {
        "rotation": 0.03,
        "zoom": 0.05,
        "contrast": 0.10,
        "noise_stddev": 0.0,
    },
    "moderate": {
        "rotation": 0.06,
        "zoom": 0.10,
        "contrast": 0.20,
        "noise_stddev": 7.65,  # 0.03 * 255
    },
    "strong": {
        "rotation": 0.10,
        "zoom": 0.20,
        "contrast": 0.35,
        "noise_stddev": 17.85,  # 0.07 * 255
    },
}


def make_ablation_sequential(level: str) -> tf.keras.Sequential:
    """Build the Keras Sequential geometric + contrast pipeline for A1/A2/A3."""
    if level not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation level '{level}'. Expected one of {list(ABLATION_CONFIGS)}.")
    cfg = ABLATION_CONFIGS[level]
    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(224, 224, 3)),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(cfg["rotation"]),
            tf.keras.layers.RandomZoom(cfg["zoom"]),
            tf.keras.layers.RandomContrast(cfg["contrast"]),
        ],
        name=f"ablation_{level}",
    )


def make_ablation_map_fn(level: str):
    """Return a tf.data mapping function `(image, label) -> (aug_image, label)` for A1/A2/A3."""
    seq = make_ablation_sequential(level)
    noise_stddev = ABLATION_CONFIGS[level]["noise_stddev"]

    def _apply(image: tf.Tensor, label: tf.Tensor):
        img = tf.expand_dims(tf.cast(image, tf.float32), axis=0)
        img = seq(img, training=True)
        img = tf.squeeze(img, axis=0)
        if noise_stddev > 0.0:
            noise = tf.random.normal(
                shape=tf.shape(img),
                mean=0.0,
                stddev=noise_stddev,
                dtype=tf.float32,
            )
            img = img + noise
        img = tf.clip_by_value(img, 0.0, 255.0)
        return img, label

    return _apply
