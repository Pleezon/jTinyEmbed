# Contributing

## Add a language

Any set of languages with [wordfreq](https://github.com/rspeer/wordfreq) word lists works. You need Python,
JDK 8+ and Maven.

```sh
pip install numpy tokenizers wordfreq model2vec huggingface_hub
hf download minishlab/potion-multilingual-128M --local-dir potion   # 512 MB
python tools/build_model.py potion fr        # or de,en,fr for a combined model
mvn verify
```

This creates `models/fr` with the model, its `pom.xml` and reference data for the tests. Then:

1. Add the artifact to the table in the [README](README.md#install).
2. Open a pull request with a few queries and the matches they find, so others can judge the quality.

Size: 1.7 MB for one language, about 0.9 MB for each further one. Add a number as the last argument to choose
how many word pieces to keep (default: 16,000 plus 8,000 per further language).

Don't commit the `potion` folder.
