/*
 * jTinyEmbed
 * Copyright (c) 2026 jTinyEmbed contributors
 * SPDX-License-Identifier: MIT
 */
package io.github.pleezon.tinyembed;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Semantic text embeddings from a <a href="https://github.com/MinishLab/model2vec">Model2Vec</a> model.
 *
 * <pre>{@code
 * Model2Vec model = Model2Vec.load("en");   // load once and keep it
 * double similarity = Model2Vec.cosineSimilarity(
 *         model.encode("how much does delivery cost"), model.encode("shipping costs"));
 * }</pre>
 *
 * <p>To search many texts, use a {@link VectorIndex}.
 *
 * <p>The model holds one vector per word piece, and a text is the average of its pieces. Word order
 * is therefore ignored, and negation has little effect. Upper and lower case are treated the same.
 *
 * <p>Models are separate artifacts named {@code jtinyembed-model-<languages>}. With a model for several
 * languages, texts in one can be compared with texts in another.
 *
 * <p>Instances are immutable and can be shared between threads.
 */
public final class Model2Vec {
    /** In META-INF because the Java module system never hides resources there. */
    private static final String MODEL_FOLDER = "META-INF/jtinyembed/";
    private static final int MAGIC = 0x4A4D3256; // "JM2V"
    private static final int VERSION = 2;
    /** Stands for a space, so that pieces at the start of a word differ from those inside one. */
    private static final char WORD_START = '\u2581';

    private final Map<String, Integer> vocab;
    private final int maxPieceLength;
    private final int dim;
    /** Log probability of each piece, used to choose between different ways to split a word. */
    private final float[] scores;
    private final double unknownScore;
    private final float[] scales;
    /** Two 4-bit weights per byte. */
    private final byte[] weights;
    private final int fingerprint;

    private Model2Vec(DataInputStream in) throws IOException {
        if (in.readInt() != MAGIC) {
            throw new IOException("Not a jTinyEmbed model file");
        }
        int version = in.readInt();
        if (version != VERSION) {
            throw new IOException("Unsupported model format version " + version);
        }
        int size = in.readInt();
        dim = in.readInt();
        if (size < 1 || dim < 2 || dim % 2 != 0 || (long) size * dim / 2 > Integer.MAX_VALUE - 8) {
            throw new IOException("Corrupt model: " + size + " pieces with " + dim + " dimensions");
        }
        vocab = new HashMap<>(size * 2);
        int longest = 0;
        for (int id = 0; id < size; id++) {
            byte[] utf8 = new byte[in.readUnsignedShort()];
            in.readFully(utf8);
            String piece = new String(utf8, StandardCharsets.UTF_8);
            vocab.put(piece, id);
            longest = Math.max(longest, piece.length());
        }
        maxPieceLength = longest;
        scores = readFloats(in, size);
        double lowest = 0;
        for (float score : scores) {
            lowest = Math.min(lowest, score);
        }
        unknownScore = lowest - 10; // the penalty used by SentencePiece
        scales = readFloats(in, size);
        weights = new byte[size * (dim / 2)];
        in.readFully(weights);
        fingerprint = 31 * Arrays.hashCode(weights) + Arrays.hashCode(scales);
    }

    private static float[] readFloats(DataInputStream in, int count) throws IOException {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            values[i] = in.readFloat();
        }
        return values;
    }

    /**
     * Loads the model of a {@code jtinyembed-model-*} artifact on the classpath.
     *
     * @param name language codes in alphabetical order, as in the artifact name: "en" or "de-en"
     * @throws FileNotFoundException if the artifact is missing
     * @throws IOException if the model can't be read
     */
    public static Model2Vec load(String name) throws IOException {
        String path = MODEL_FOLDER + name + ".bin";
        InputStream in = Model2Vec.class.getClassLoader().getResourceAsStream(path);
        ClassLoader context = Thread.currentThread().getContextClassLoader();
        if (in == null && context != null) {
            in = context.getResourceAsStream(path);
        }
        if (in == null) {
            throw new FileNotFoundException("Model '" + name + "' is not on the classpath. "
                    + "Add the dependency io.github.pleezon:jtinyembed-model-" + name);
        }
        try (InputStream model = in) {
            return load(model);
        }
    }

    /**
     * Loads a model file from anywhere, such as a download. Does not close the stream.
     *
     * @throws IOException if reading fails or the file is not a complete model
     */
    public static Model2Vec load(InputStream in) throws IOException {
        try {
            return new Model2Vec(new DataInputStream(new BufferedInputStream(in, 1 << 16)));
        } catch (EOFException e) {
            throw new IOException("Corrupt model: the file is incomplete", e);
        }
    }

    /** Number of dimensions, which is the length of every vector. */
    public int dim() {
        return dim;
    }

    /** Tells models apart, so that vectors of different ones are not mixed. */
    int fingerprint() {
        return fingerprint;
    }

    /** Embeds one text as a vector of length 1, or all zeros if the text contains no known word piece. */
    public double[] encode(String text) {
        double[] v = new double[dim];
        for (int id : pieceIds(text)) {
            double scale = scales[id];
            int offset = id * (dim / 2);
            for (int j = 0; j < dim; j += 2) {
                byte pair = weights[offset + j / 2];
                v[j] += (pair >> 4) * scale;
                v[j + 1] += ((byte) (pair << 4) >> 4) * scale;
            }
        }
        double length = Math.sqrt(dot(v, v));
        for (int j = 0; length > 0 && j < dim; j++) {
            v[j] /= length;
        }
        return v;
    }

    /** Embeds several texts. Returns one vector per text, in the same order. */
    public double[][] encode(List<String> texts) {
        double[][] vectors = new double[texts.size()][];
        for (int i = 0; i < vectors.length; i++) {
            vectors[i] = encode(texts.get(i));
        }
        return vectors;
    }

    /**
     * How similar two vectors are, from -1 to 1. Returns 0 if either is all zeros. Only vectors from the same
     * model can be compared.
     *
     * @throws IllegalArgumentException if the vectors differ in length
     */
    public static double cosineSimilarity(double[] a, double[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException("Vector dimension mismatch: " + a.length + " and " + b.length);
        }
        double lengths = Math.sqrt(dot(a, a)) * Math.sqrt(dot(b, b));
        return lengths == 0 ? 0 : dot(a, b) / lengths;
    }

    private static double dot(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    @Override
    public String toString() {
        return "Model2Vec(dim=" + dim + ", vocab=" + vocab.size() + ")";
    }

    // --- Tokenizer: the same result as the model's Hugging Face tokenizer, a SentencePiece unigram model ---

    /**
     * Splits a text into the most probable sequence of known pieces and returns their ids. Characters
     * the model does not know are left out.
     */
    List<Integer> pieceIds(String text) {
        String s = normalize(text);
        int n = s.length();
        // For every position: the best way to get there from the start of the text.
        double[] best = new double[n + 1];
        int[] previous = new int[n + 1];
        int[] pieceTo = new int[n + 1];
        Arrays.fill(best, 1, n + 1, Double.NEGATIVE_INFINITY);
        for (int start = 0; start < n; ) {
            int next = start + Character.charCount(s.codePointAt(start));
            boolean nextReached = false;
            for (int end = next; end <= n && end - start <= maxPieceLength; end++) {
                Integer id = vocab.get(s.substring(start, end));
                if (id != null) {
                    nextReached |= end == next;
                    double score = best[start] + scores[id];
                    if (score > best[end]) {
                        best[end] = score;
                        previous[end] = start;
                        pieceTo[end] = id;
                    }
                }
            }
            if (!nextReached && best[start] + unknownScore > best[next]) {
                best[next] = best[start] + unknownScore;
                previous[next] = start;
                pieceTo[next] = -1;
            }
            start = next;
        }
        List<Integer> ids = new ArrayList<>();
        for (int end = n; end > 0; end = previous[end]) {
            if (pieceTo[end] >= 0) {
                ids.add(pieceTo[end]);
            }
        }
        Collections.reverse(ids);
        return ids;
    }

    /** Lower-cases and unifies characters, separates punctuation and marks where words start. */
    private static String normalize(String text) {
        String s = Normalizer.normalize(text.toLowerCase(Locale.ROOT), Normalizer.Form.NFKC);
        StringBuilder out = new StringBuilder(s.length() + 8);
        boolean wordStart = true;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (isSpace(c)) {
                wordStart = true;
            } else if (!isIgnored(c)) {
                boolean punctuation = c > ' ' && c < 0x7F && !Character.isLetterOrDigit(c);
                if (wordStart || punctuation) {
                    out.append(WORD_START);
                }
                out.append(c);
                wordStart = punctuation;
            }
        }
        return out.toString();
    }

    private static boolean isSpace(char c) {
        return c == '\t' || c == '\n' || c == '\f' || c == '\r' || c == 0x85 || Character.isSpaceChar(c)
                || (c >= 0x200B && c <= 0x200F) || c == 0xFEFF // zero-width characters and direction marks
                || c == 0xFFFD || c == WORD_START;
    }

    private static boolean isIgnored(char c) {
        return (c > 0 && c < ' ') || c == 0x7F || c == 0x8F || c == 0x9F;
    }
}
