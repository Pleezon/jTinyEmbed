# Copyright (c) 2026 jTinyEmbed contributors
# SPDX-License-Identifier: MIT
"""Creates or updates the model module for a set of languages, by cutting down potion-multilingual-128M.

Usage: python tools/build_model.py path/to/potion-multilingual-128M LANGUAGES [PIECES]
       python tools/build_model.py path/to/potion-multilingual-128M de,en
Needs: pip install numpy tokenizers wordfreq model2vec

LANGUAGES are codes supported by wordfreq. PIECES defaults to 16,000 for one language plus 8,000 for each
further one. This writes everything in models/<languages> and lists it in models/pom.xml.

The model folder must contain config.json, tokenizer.json and model.safetensors from
https://huggingface.co/minishlab/potion-multilingual-128M. The published models were made from revision
73908c3438cf03b6a01bcb9611d62b23d0726f08 with wordfreq 3.

It keeps every single character the languages use, then the pieces that make up their most frequent
words. Words are lower-cased, so the result only suits lower-case text (Model2Vec.java takes care of it).

Format, big-endian:
  4 bytes  "JM2V"
  int32    format version (2)
  int32    number of pieces
  int32    dimensions (even)
  pieces   uint16 byte length + UTF-8, in id order
  float32  one tokenizer score (log probability) per piece
  float32  one scale per piece
  int4     pieces x dimensions, two per byte, high half first; value = int4 * scale of its piece
"""
import json
import os
import re
import struct
import sys

import numpy as np
import wordfreq
from model2vec import StaticModel
from tokenizers import Tokenizer

WORDS_PER_LANGUAGE = 300000
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

# Mostly odd input, to compare the Java tokenizer with the original one.
TEXTS = [
    "I forgot my login",
    "resetPassword",
    "how much does delivery cost",
    "Wann habt ihr geöffnet?",
    "Où est passé mon colis ?",
    "Übergrößenträger, Rüstungshaltbarkeit; daß ẞ ß",
    "The quick brown fox, isn't it? $5+3=8 <b>`x`~|^_y</b>",
    "Smörgåsbord naïve CAFÉ straße ŁÓDŹ İstanbul ΟΔΟΣ Привет",
    "こんにちは世界 你好世界 한국어 हिन्दी العربية",
    "zero\u200bwidth\ufeff non\u00a0breaking\ttab\nline\u2028sep nul\u0000char \ufffd soft\u00adhyphen",
    "“quotes” — dash… ½ x² €10 ™ ﬁ",
    "control\u000bchars\u0085here unassigned a\u0378b",
    "unknown \U0001F9FF emoji \U0001F600 inside\U0001F9FFword",
    "a" * 100 + " " + "a" * 101,
    "supercalifragilisticexpialidocious",
    "",
    "\U0001F9FF",
]

POM = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 http://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>

  <parent>
    <groupId>io.github.pleezon</groupId>
    <artifactId>jtinyembed-models</artifactId>
    <version>%(version)s</version>
  </parent>

  <artifactId>jtinyembed-model-%(name)s</artifactId>
  <name>jTinyEmbed model: %(name)s</name>
  <description>Embedding model for jTinyEmbed. Languages: %(name)s</description>

  <properties>
    <model.name>%(name)s</model.name>
    <module.name>io.github.pleezon.tinyembed.model.%(module)s</module.name>
  </properties>
</project>
"""


def cut(source, languages, size):
    """Returns the reduced tokenizer definition and its float32 vectors. Ids 0 and 1 are [PAD] and [UNK]."""
    with open(os.path.join(source, "config.json"), encoding="utf-8") as f:
        assert json.load(f)["normalize"], "expected a model with normalized output"
    with open(os.path.join(source, "tokenizer.json"), encoding="utf-8") as f:
        definition = json.load(f)
    model = definition["model"]
    assert model["type"] == "Unigram" and model["unk_id"] == 1 and not model["byte_fallback"], "unsupported tokenizer"
    vocab = model["vocab"]
    path = os.path.join(source, "model.safetensors")
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(length))["embeddings"]
    assert info["dtype"] == "F32" and info["shape"][0] == len(vocab), "expected one float32 vector per piece"
    vectors = np.memmap(path, dtype="<f4", mode="r", offset=8 + length, shape=tuple(info["shape"]))

    tokenizer = Tokenizer.from_str(json.dumps(definition))
    importance = np.zeros(len(vocab))
    for language in languages:
        words = wordfreq.top_n_list(language, WORDS_PER_LANGUAGE, "best")
        usage = np.zeros(len(vocab))
        for word, encoding in zip(words, tokenizer.encode_batch(words, add_special_tokens=False)):
            for i in encoding.ids:
                usage[i] += wordfreq.word_frequency(word, language, "best")
        importance = np.maximum(importance, usage / usage.sum())

    used = [int(i) for i in np.argsort(-importance, kind="stable") if importance[i] > 0 and i > 1]
    characters = [i for i in used if len(vocab[i][0].replace("\u2581", "")) <= 1]
    keep = [0, 1] + sorted(list(dict.fromkeys(characters + used))[:size])
    model["vocab"] = [vocab[i] for i in keep]
    return definition, np.array(vectors[keep])


def quantize(vectors):
    """Rounds weights to integers from -7 to 7, with one scale per piece because lengths differ a lot."""
    scales = np.abs(vectors).max(axis=1) / 7
    scales[scales == 0] = 1
    scales = scales.astype(">f4")
    return np.clip(np.rint(vectors / scales[:, None]), -7, 7).astype(np.int8), scales


def write(target, definition, vectors):
    pieces, vectors = definition["model"]["vocab"][2:], vectors[2:]
    integers, scales = quantize(vectors)
    nibbles = integers.view(np.uint8) & 15
    with open(target, "wb") as f:
        f.write(b"JM2V" + struct.pack(">iii", 2, *vectors.shape))
        for piece, _ in pieces:
            data = piece.encode("utf-8")
            f.write(struct.pack(">H", len(data)) + data)
        f.write(np.array([score for _, score in pieces], dtype=">f4").tobytes())
        f.write(scales.tobytes())
        f.write((nibbles[:, ::2] << 4 | nibbles[:, 1::2]).tobytes())
    print("%s: %d pieces, %d dimensions, %d bytes" % (os.path.basename(target), *vectors.shape, os.path.getsize(target)))


def write_reference(target, definition, vectors):
    integers, scales = quantize(vectors)
    rounded = integers * scales.astype(np.float32)[:, None]
    model = StaticModel(rounded, Tokenizer.from_str(json.dumps(definition)), normalize=True)
    with open(target, "w", encoding="ascii", newline="\n") as f:
        f.write("count=%d\n" % len(TEXTS))
        for i, text in enumerate(TEXTS):
            ids = model.tokenizer.encode(text.lower(), add_special_tokens=False).ids
            f.write("%d.text=%s\n" % (i, escape(text)))
            f.write("%d.ids=%s\n" % (i, [x - 2 for x in ids if x > 1]))  # Java has no [PAD] and [UNK]
            f.write("%d.vector=%s\n" % (i, " ".join("%.7g" % x for x in model.encode(text.lower()))))


def escape(text):
    """Escapes a value for a Java properties file."""
    units = text.encode("utf-16-be")
    chars = [chr(units[i] << 8 | units[i + 1]) for i in range(0, len(units), 2)]
    return "".join(c if c == " " or c.isascii() and c.isalnum() else "\\u%04x" % ord(c) for c in chars)


def add_module(name):
    path = os.path.join(MODELS, "pom.xml")
    with open(path, encoding="utf-8") as f:
        parent = f.read()
    modules = set(re.findall("<module>(.*?)</module>", parent)) | {name}
    listing = "".join("    <module>%s</module>\n" % m for m in sorted(modules))
    updated = re.sub(r"<modules>.*?</modules>", lambda _: "<modules>\n%s  </modules>" % listing, parent, flags=re.S)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    version = re.search(r"<parent>.*?<version>(.*?)</version>", parent, re.S).group(1)
    with open(os.path.join(MODELS, name, "pom.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(POM % {"name": name, "module": name.replace("-", "_"), "version": version})


def main():
    source = sys.argv[1]
    languages = sorted(set(sys.argv[2].split(",")))
    unknown = set(languages) - set(wordfreq.available_languages("best"))
    if unknown:
        sys.exit("No word frequencies for: " + ", ".join(sorted(unknown)))
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 8000 + 8000 * len(languages)
    name = "-".join(languages)

    definition, vectors = cut(source, languages, size)
    resources = os.path.join(MODELS, name, "src", "main", "resources", "META-INF", "jtinyembed")
    test_resources = os.path.join(MODELS, name, "src", "test", "resources")
    os.makedirs(resources, exist_ok=True)
    os.makedirs(test_resources, exist_ok=True)
    write(os.path.join(resources, name + ".bin"), definition, vectors)
    write_reference(os.path.join(test_resources, "reference.properties"), definition, vectors)
    add_module(name)


if __name__ == "__main__":
    main()
