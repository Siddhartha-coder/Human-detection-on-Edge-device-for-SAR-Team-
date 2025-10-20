import tensorflow as tf
import sys

def inspect_tfrecord(tfrecord_path, num_examples=1):
    raw_dataset = tf.data.TFRecordDataset(tfrecord_path)
    for i, raw_record in enumerate(raw_dataset.take(num_examples)):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        print(f"\n--- Example {i+1} ---")
        for key, value in example.features.feature.items():
            kind = value.WhichOneof("kind")
            data = getattr(value, kind)
            if kind == "bytes_list":
                data_preview = str(data.value[0])[:80] + "..."
            else:
                data_preview = list(data.value)
            print(f"{key}: {data_preview}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_tfrecord.py <path_to_tfrecord> [num_examples]")
        sys.exit(1)

    path = sys.argv[1]
    num = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    inspect_tfrecord(path, num)
