"""
Model definition for the waste classifier (transfer learning with MobileNetV2).

The network is assembled from four parts:

    raw RGB image (224 x 224 x 3, values 0-255)
      -> data augmentation      random flips, rotation, zoom, brightness and
                                contrast; only active during training
      -> rescaling              0-255 pixels -> -1..1, the range MobileNetV2
                                was trained with on ImageNet
      -> MobileNetV2 base       pre-trained on ImageNet, top classifier removed
      -> new classification head
           GlobalAveragePooling2D -> Dropout -> Dense(6, softmax)

Because augmentation and rescaling are layers *inside* the model, the saved
``.keras`` file contains the complete preprocessing. Anything that uses the
model (prediction script, web app) only has to resize an image to 224 x 224
and pass the raw pixel values. Only built-in Keras layers are used (no Lambda
layers), so the file reloads with a plain ``keras.models.load_model``.

Training happens in two stages (see ``train.py``):
  1. The MobileNetV2 base is frozen and only the new head is trained.
  2. ``unfreeze_for_finetuning`` unfreezes the top of the base so it can be
     fine-tuned with a much lower learning rate.
"""

import keras
from keras import layers

import config

# Name given to the MobileNetV2 sub-model so it can be found again later.
BASE_MODEL_NAME = "mobilenetv2_base"
DEFAULT_DROPOUT_RATE = 0.3


def build_augmentation() -> keras.Sequential:
    """
    Create the data augmentation block.

    TrashNet photos are taken against a plain white background under similar
    lighting, so random geometric and colour changes help the model cope with
    the more varied photos it will meet in real use. Keras only applies these
    layers in training mode; at prediction time they pass images through
    unchanged.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.1),  # up to +/- 36 degrees
            layers.RandomZoom(0.2),  # zoom in or out by up to 20%
            layers.RandomBrightness(0.2, value_range=(0, 255)),
            layers.RandomContrast(0.2, value_range=(0, 255)),
        ],
        name="augmentation",
    )


def build_model(
    num_classes: int = config.NUM_CLASSES,
    img_size: int = config.IMG_SIZE,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    base_weights: str | None = "imagenet",
) -> keras.Model:
    """
    Build the classifier with a frozen MobileNetV2 base (stage 1 of training).

    Args:
        num_classes: Number of output classes (6 for TrashNet).
        img_size: Height and width of the square input images.
        dropout_rate: Fraction of features dropped in the head during training.
        base_weights: ``"imagenet"`` for pre-trained weights, or ``None`` for a
            randomly initialised base (used by the unit tests to avoid a download).

    Returns:
        An uncompiled Keras model mapping raw RGB images to class probabilities.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    x = build_augmentation()(inputs)
    # MobileNetV2 expects pixels in [-1, 1]: x / 127.5 - 1.
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="rescaling")(x)

    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights=base_weights,
        name=BASE_MODEL_NAME,
    )
    base_model.trainable = False
    # training=False keeps the base's BatchNormalization layers in inference
    # mode, even later when some of the base is unfrozen for fine-tuning.
    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="waste_classifier")


def compile_model(model: keras.Model, learning_rate: float) -> None:
    """Compile the model with the Adam optimiser and cross-entropy loss."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",  # labels are integers, not one-hot
        metrics=["accuracy"],
    )


def unfreeze_for_finetuning(model: keras.Model, n_layers: int) -> int:
    """
    Unfreeze the top ``n_layers`` layers of the MobileNetV2 base (stage 2).

    The lower layers detect generic features (edges, textures) and stay frozen;
    the upper layers detect more task-specific shapes and are allowed to adapt
    to waste images. BatchNormalization layers are kept frozen so their
    ImageNet statistics are not disturbed by the small TrashNet batches.

    The model must be compiled again after calling this function for the
    change to take effect.

    Args:
        model: A model created by ``build_model``.
        n_layers: How many layers, counted from the top of the base, to unfreeze.

    Returns:
        The number of layers that are now trainable (BatchNormalization excluded).
    """
    base_model = model.get_layer(BASE_MODEL_NAME)
    base_model.trainable = True
    first_trainable_index = len(base_model.layers) - max(0, n_layers)

    n_unfrozen = 0
    for index, layer in enumerate(base_model.layers):
        is_batch_norm = isinstance(layer, layers.BatchNormalization)
        layer.trainable = index >= first_trainable_index and not is_batch_norm
        n_unfrozen += int(layer.trainable)
    return n_unfrozen
