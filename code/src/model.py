"""
Multi-output EfficientNetB0 nutritional regression architecture (`4,378,792` parameters).

Architecture:
  - ImageNet-pretrained EfficientNetB0 backbone (`4,049,571` parameters)
  - GlobalAveragePooling2D (1,280-D feature vector)
  - Dense(256, activation="relu") -> Dropout(0.30) -> Dense(5, activation="linear")
  - Head trainable parameters in Phase 1: `329,221` (`1280*256 + 256 + 256*5 + 5`)

Predicts 5 standardized targets `[mass, calories, protein, fat, carbohydrate]`.
Note: `tf.keras.applications.EfficientNetB0` expects `[0, 255]` float32 RGB inputs
because internal rescaling/normalization layers are embedded in the backbone.
"""

import tensorflow as tf


TARGET_COLUMNS = ["mass", "calories", "protein", "fat", "carbohydrate"]


def build_nutrition_model(
    input_shape=(224, 224, 3),
    num_targets: int = 5,
    weights: str = "imagenet",
    trainable_backbone: bool = False,
) -> tf.keras.Model:
    """Construct the exact EfficientNetB0 + dense multi-output regression network (4,378,792 params)."""
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )
    backbone.trainable = trainable_backbone

    inputs = tf.keras.Input(shape=input_shape, name="food_image")
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="fc1")(x)
    x = tf.keras.layers.Dropout(0.30, name="drop1")(x)
    outputs = tf.keras.layers.Dense(num_targets, activation="linear", name="nutrition_outputs")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="efficientnetb0_nutrition_regressor")


def unfreeze_top_layers(model: tf.keras.Model, unfreeze_last_n: int = 40) -> tf.keras.Model:
    """
    Unfreeze the top layers of the EfficientNetB0 backbone for Phase-2 / Phase-3 fine-tuning,
    keeping BatchNormalization layers frozen for small-batch stability.
    """
    backbone = next(
        (layer for layer in model.layers if "efficientnet" in layer.name.lower()),
        model.layers[1],
    )
    backbone.trainable = True
    if unfreeze_last_n > 0:
        for layer in backbone.layers[:-unfreeze_last_n]:
            layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return model
