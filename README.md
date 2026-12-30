# jTinyEmbed

Multilingual Semantic Text Embeddings in 2 MB of plain Java 8.

- **Small:** 1.7 MB for one language, cut from a 512 MB model with little quality loss.
- **Fast on any CPU:** about 9 µs per short text, 40 ms to load.
- **Runs anywhere:** Java 8+, no native libraries, works offline.
- **Cross-language:** search English content with German queries.

> Disclaimer: The code, tests and documentation were written by an AI agent and verified by a human.

## Install

Pick your languages:

| Artifact | Languages | Jar |
|---|---|---:|
| `jtinyembed-model-en` | English | 1.7 MB |
| `jtinyembed-model-de` | German | 1.7 MB |
| `jtinyembed-model-de-en` | German + English | 2.6 MB |

```kotlin
implementation("io.github.pleezon:jtinyembed-model-en:0.1.0")
```

```xml
<dependency>
    <groupId>io.github.pleezon</groupId>
    <artifactId>jtinyembed-model-en</artifactId>
    <version>0.1.0</version>
</dependency>
```

Another language? [Add it with one command](CONTRIBUTING.md#add-a-language).

## Use

```java
Model2Vec model = Model2Vec.load("en");   // once; thread-safe

double[] a = model.encode("how much does delivery cost");
double[] b = model.encode("shipping costs");
double similarity = Model2Vec.cosineSimilarity(a, b);   // -1 to 1, here 0.74
```

### Search

`VectorIndex` finds the keys whose texts are closest to a query:

```java
VectorIndex index = new VectorIndex(model);
index.add("password", "reset your password");
index.add("password", "I can't log in");   // several texts per key
index.add("shipping", "shipping costs");

for (VectorIndex.Match match : index.search("how much does delivery cost", 5)) {
    System.out.println(match.key() + " " + match.score());   // best first: shipping
}
```

With `de-en`, the German query "Wie viel kostet der Versand?" finds `shipping` too.

### Save and load

Any stream works, including a resource in your jar:

```java
try (OutputStream out = Files.newOutputStream(path)) {
    index.save(out);
}
try (InputStream in = Files.newInputStream(path)) {
    index = VectorIndex.load(model, in);
}
```

Or search the file without loading it. It is read in blocks of 64 KB:

```java
try (InputStream in = Files.newInputStream(path)) {
    List<VectorIndex.Match> matches = VectorIndex.search(model, in, "I forgot my login", 5);
}
```

### Append

Add entries to a file, or create it, without loading it:

```java
try (OutputStream out = Files.newOutputStream(path, StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
    VectorIndex.Writer writer = new VectorIndex.Writer(model, out);
    writer.add("hours", "opening hours");
    writer.finish();   // completes this batch
}
```

To remove or replace entries, load the index and save it again.

### Speed

| Texts | File | Search in memory | Search from disk |
|---:|---:|---:|---:|
| 1,000 | 0.3 MB | 0.1 ms | 0.3 ms |
| 100,000 | 28 MB | 11 ms | 16 ms |
| 1,000,000 | 277 MB | – | 166 ms |

One core of an i9-9900K, file already cached by the operating system. The million was written and searched with
a 32 MB heap.

## Benchmarks

Agreement with human similarity ratings (STS benchmark, Spearman correlation, higher is better):

| Model | Size | English | German | German ↔ English |
|---|---:|---:|---:|---:|
| Original | 512 MB | 0.74 | 0.67 | 0.52 |
| `de-en` | 2.6 MB | 0.72 | 0.66 | 0.50 |
| `en` | 1.7 MB | 0.73 | – | – |
| `de` | 1.7 MB | – | 0.65 | – |

Lower-cased text, 1,379 sentence pairs. Speed measured with `de-en` on one core of an i9-9900K.

## Limits

- Ignores word order and mostly misses negation.
- Weak on single words and jargon. Give each entry a short description.
- Only compare vectors from the same model.

## How it works

The models are cut from [potion-multilingual-128M](https://huggingface.co/minishlab/potion-multilingual-128M),
a [Model2Vec](https://github.com/MinishLab/model2vec) model: only the word pieces a language needs, at 4 bits
per weight. Encoding is a table lookup and an average.

## License

[MIT](LICENSE). The models are by MinishLab, based on work by BAAI and Meta, also MIT. Keep
[THIRD-PARTY-NOTICES.txt](models/shared/META-INF/THIRD-PARTY-NOTICES.txt) when you shade a model jar.
