import tensorflow as tf

class CityscapesDataPipeline:

    def __init__(self, tfrecord_paths, batch_size=8):
        self.tfrecord_paths = tfrecord_paths
        self.batch_size = batch_size

    # 1. Lecture TFRecords
    def load_raw_datasets(self):
        return {
            split: tf.data.TFRecordDataset(str(path))
            for split, path in self.tfrecord_paths.items()
        }

    # 2. Parsing
    @staticmethod
    def parse_example(example_proto):
        feature_description = {
            "image": tf.io.FixedLenFeature([], tf.string),
            "mask": tf.io.FixedLenFeature([], tf.string),
        }

        example = tf.io.parse_single_example(example_proto, feature_description)

        image = tf.io.decode_png(example["image"], channels=3)
        mask = tf.io.decode_png(example["mask"], channels=1)

        return image, mask

    # 3. Normalisation
    @staticmethod
    def normalize_image_mask(image, mask):
        image = tf.cast(image, tf.float32) / 255.0
        return image, mask

    # 4. Construction dataset
    def build_dataset(self, raw_dataset, training=True):
        ds = raw_dataset.map(self.parse_example, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.map(self.normalize_image_mask, num_parallel_calls=tf.data.AUTOTUNE)

        if training:
            ds = ds.shuffle(1000)

        ds = ds.batch(self.batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)

        return ds

    # 5. API propre
    def get_datasets(self):
        raw_datasets = self.load_raw_datasets()

        train_ds = self.build_dataset(raw_datasets["train"], training=True)
        val_ds   = self.build_dataset(raw_datasets["val"], training=False)
        test_ds  = self.build_dataset(raw_datasets["test"], training=False)

        return train_ds, val_ds, test_ds

    def get_train_dataset(self):
        return self.build_dataset(
            self.load_raw_datasets()["train"],
            training=True
        )

    def get_val_dataset(self):
        return self.build_dataset(
            self.load_raw_datasets()["val"],
            training=False
        )

    def get_test_dataset(self):
        return self.build_dataset(
            self.load_raw_datasets()["test"],
            training=False
        )