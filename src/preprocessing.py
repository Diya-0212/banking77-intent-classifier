"""Text cleaning and label encoding, shared by training and inference."""
import json
import unicodedata


def clean_text(text):
    """Apply light cleaning. Words and punctuation are deliberately kept."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Turn look-alike characters (such as full-width letters) into standard ones.
    text = unicodedata.normalize("NFKC", text)
    # Phones often type a curly apostrophe: make can’t and can't identical.
    text = text.replace("\u2019", "'")
    text = text.lower()
    # Remove line breaks, tabs and repeated spaces.
    return " ".join(text.split())


def build_label_list(train_labels):
    """Return the unique intent names in a fixed (sorted) order.

    A label's position in this list is its number (label id).
    """
    return sorted(set(train_labels))


def encode_labels(labels, label_list):
    """Convert intent names to numbers. An unknown name raises KeyError."""
    label_to_id = {name: number for number, name in enumerate(label_list)}
    return [label_to_id[name] for name in labels]


def save_label_list(label_list, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(label_list, indent=2), encoding="utf-8")


def load_label_list(path):
    return json.loads(path.read_text(encoding="utf-8"))
