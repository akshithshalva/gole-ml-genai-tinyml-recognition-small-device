
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers as L


@tf.keras.utils.register_keras_serializable(package="GoleTinyML")
class VerticalMeanPooling(L.Layer):
    """Average CNN features over the vertical image dimension."""

    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=1)

    def get_config(self):
        return super().get_config()


def build_model(height=64, width=512, n_classes=101):
    """Build CNN recogniser. Final class is reserved for CTC blank."""
    inp = tf.keras.Input((height, width, 1), name="image")
    x = inp

    for filters, pool in [
        (16, (2, 2)),
        (32, (2, 2)),
        (48, (2, 1)),
    ]:
        x = L.Conv2D(
            filters, 3, padding="same", use_bias=False
        )(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPool2D(pool)(x)

    x = VerticalMeanPooling(name="vertical_pool")(x)
    x = L.Dense(64, activation="relu")(x)

    out = L.Dense(
        n_classes,
        activation="softmax",
        name="glyph_probabilities"
    )(x)

    return tf.keras.Model(inp, out, name="gole_tiny_ctc")


class CTCLossModel(tf.keras.Model):
    def __init__(self, recognizer):
        super().__init__()
        self.recognizer = recognizer
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def _calculate_loss(self, images, labels, label_len, training):
        probs = self.recognizer(images, training=training)
        batch = tf.shape(images)[0]

        input_len = tf.fill([batch], tf.shape(probs)[1])
        label_len = tf.cast(
            tf.reshape(label_len, [-1]), tf.int32
        )

        loss = tf.nn.ctc_loss(
            labels=tf.cast(labels, tf.int32),
            logits=tf.math.log(probs + 1e-7),
            label_length=label_len,
            logit_length=input_len,
            logits_time_major=False,
            blank_index=-1
        )

        return tf.reduce_mean(loss)

    def train_step(self, data):
        images, labels, label_len = data

        with tf.GradientTape() as tape:
            loss = self._calculate_loss(
                images, labels, label_len, training=True
            )

        grads = tape.gradient(
            loss, self.recognizer.trainable_variables
        )

        pairs = [
            (g, v)
            for g, v in zip(
                grads, self.recognizer.trainable_variables
            )
            if g is not None
        ]

        self.optimizer.apply_gradients(pairs)
        self.loss_tracker.update_state(loss)

        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        images, labels, label_len = data

        loss = self._calculate_loss(
            images, labels, label_len, training=False
        )

        self.loss_tracker.update_state(loss)

        return {"loss": self.loss_tracker.result()}
