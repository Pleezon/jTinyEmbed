/*
 * jTinyEmbed
 * Copyright (c) 2026 jTinyEmbed contributors
 * SPDX-License-Identifier: MIT
 */
package io.github.pleezon.tinyembed;

import java.io.BufferedOutputStream;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Finds the keys whose texts are closest in meaning to a query.
 *
 * <pre>{@code
 * VectorIndex index = new VectorIndex(model);
 * index.add("password", "reset your password");
 * index.add("password", "I can't log in");   // a key can have several texts
 * index.add("shipping", "shipping costs");
 * String key = index.search("how much does delivery cost", 1).get(0).key();   // "shipping"
 * }</pre>
 *
 * <p>An index can be {@linkplain #save saved} and {@linkplain #load loaded}. One that is too large for memory
 * can be written with a {@link Writer} and searched {@linkplain #search(Model2Vec, InputStream, String, int)
 * directly from its file}, in blocks of about 64 KB. More entries can be appended to a file later.
 *
 * <p>Every search compares the query with all entries, so results are exact and the time grows with their
 * number. Only keys and vectors are kept, not the texts. A text without any known word piece is never found.
 *
 * <p>Several threads can search at the same time, but not while another one adds or removes entries.
 */
public final class VectorIndex {
    private static final int MAGIC = 0x4A544549; // "JTEI"
    private static final int VERSION = 1;
    private static final int END = 0;
    private static final int ENTRY = 1;
    private static final int BUFFER = 1 << 16;
    private static final float NO_SCORE = Float.NEGATIVE_INFINITY;

    private final Model2Vec model;
    private final List<Entry> entries = new ArrayList<>();

    /** Creates an empty index in memory. */
    public VectorIndex(Model2Vec model) {
        this.model = model;
    }

    /** Adds a text that leads to the key. A key can have any number of texts. */
    public void add(String key, String text) {
        entries.add(new Entry(key, model.encode(text)));
    }

    /** Removes all texts of a key. Returns false if there were none. */
    public boolean remove(String key) {
        return entries.removeIf(entry -> entry.key.equals(key));
    }

    /** Number of texts. */
    public int size() {
        return entries.size();
    }

    /**
     * Returns the best matching keys, best first. Each key appears once, with the score of its best text. Weak
     * matches are included, so check the score if there may be no good one. The list is empty if the index is
     * empty or the query contains no known word piece.
     *
     * @param limit the most keys to return, at least 1
     */
    public List<Match> search(String query, int limit) {
        Search search = new Search(model.encode(query), limit);
        for (Entry entry : entries) {
            float score = search.score(entry.vector, 0, entry.scale);
            if (search.qualifies(score)) {
                search.add(entry.key, score);
            }
        }
        return search.matches;
    }

    /** Writes the index to a file or other stream. Does not close the stream. */
    public void save(OutputStream out) throws IOException {
        Writer writer = new Writer(model, out);
        for (Entry entry : entries) {
            writer.write(entry);
        }
        writer.finish();
    }

    /**
     * Reads a saved index into memory, up to the end of the stream. Does not close the stream.
     *
     * @param model the model the index was created with
     * @throws IOException if reading fails, the index is incomplete or it was created with a different model
     */
    public static VectorIndex load(Model2Vec model, InputStream in) throws IOException {
        VectorIndex index = new VectorIndex(model);
        Reader reader = new Reader(model, in);
        while (reader.next()) {
            byte[] vector = Arrays.copyOfRange(reader.buffer, reader.vector, reader.vector + model.dim());
            index.entries.add(new Entry(reader.key(), vector, reader.scale));
        }
        return index;
    }

    /**
     * Searches a saved index without loading it, by reading the stream once from start to end. Gives the same
     * result as {@link #search(String, int)}. Does not close the stream.
     *
     * @param model the model the index was created with
     * @param limit the most keys to return, at least 1
     * @throws IOException if reading fails, the index is incomplete or it was created with a different model
     */
    public static List<Match> search(Model2Vec model, InputStream in, String query, int limit) throws IOException {
        Search search = new Search(model.encode(query), limit);
        Reader reader = new Reader(model, in);
        while (reader.next()) {
            float score = search.score(reader.buffer, reader.vector, reader.scale);
            if (search.qualifies(score)) {
                search.add(reader.key(), score);
            }
        }
        return search.matches;
    }

    /** A key and how well it matches. */
    public static final class Match {
        private final String key;
        private final float score;

        private Match(String key, float score) {
            this.key = key;
            this.score = score;
        }

        /** The key that was added with the matching text. */
        public String key() {
            return key;
        }

        /** Cosine similarity, from -1 to 1. */
        public float score() {
            return score;
        }

        @Override
        public String toString() {
            return key + " (" + score + ")";
        }
    }

    /**
     * Writes an index entry by entry, without keeping it in memory. The result is the same as from
     * {@link VectorIndex#save}.
     *
     * <p>To add entries to an existing index file, open it for appending. Use the same model, and one writer at
     * a time. The file can't be read until {@link #finish} has been called.
     *
     * <pre>{@code
     * try (OutputStream out = Files.newOutputStream(path, StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
     *     VectorIndex.Writer writer = new VectorIndex.Writer(model, out);
     *     writer.add("hours", "opening hours");
     *     writer.finish();
     * }
     * }</pre>
     */
    public static final class Writer {
        private final Model2Vec model;
        private final DataOutputStream out;

        /** Starts an index, or a new section of an existing one. Neither this class nor {@link #finish} closes the stream. */
        public Writer(Model2Vec model, OutputStream out) throws IOException {
            this.model = model;
            this.out = new DataOutputStream(new BufferedOutputStream(out, BUFFER));
            this.out.writeInt(MAGIC);
            this.out.writeInt(VERSION);
            this.out.writeInt(model.dim());
            this.out.writeInt(model.fingerprint());
        }

        /**
         * Adds a text that leads to the key. A key can have any number of texts.
         *
         * @throws IOException if writing fails or the key is longer than 65,535 bytes
         */
        public void add(String key, String text) throws IOException {
            write(new Entry(key, model.encode(text)));
        }

        /** Marks the added entries as complete. Must be called last, or the index will be rejected when read. */
        public void finish() throws IOException {
            out.writeByte(END);
            out.flush();
        }

        private void write(Entry entry) throws IOException {
            out.writeByte(ENTRY);
            out.write(entry.vector);
            out.writeFloat(entry.scale);
            out.writeUTF(entry.key);
        }
    }

    /**
     * Reads a saved index in large blocks. Entries stay in the buffer, because copying each one out would make
     * a search about twice as slow.
     */
    private static final class Reader {
        private final Model2Vec model;
        private final InputStream in;
        /** Has room for the longest possible entry. */
        final byte[] buffer;
        private int position;
        private int end;

        /** Where the vector of the current entry starts in the buffer. */
        int vector;
        float scale;
        private int key;

        Reader(Model2Vec model, InputStream in) throws IOException {
            this.model = model;
            this.in = in;
            buffer = new byte[BUFFER + model.dim() + 16];
            readHeader();
        }

        /** Moves to the next entry. A file has one section, with its own header, for each writer that added to it. */
        boolean next() throws IOException {
            int marker;
            while ((marker = buffer[require(1)]) == END) {
                if (!available(1)) {
                    return false;
                }
                readHeader();
            }
            if (marker != ENTRY) {
                throw new IOException("Corrupt index");
            }
            int size = model.dim() + 6; // vector, scale and key length
            if (!available(size)) {
                throw incomplete();
            }
            int length = (buffer[position + size - 2] & 0xFF) << 8 | buffer[position + size - 1] & 0xFF;
            vector = require(size + length);
            key = vector + size - 2;
            scale = Float.intBitsToFloat(intAt(key - 4));
            return true;
        }

        String key() throws IOException {
            return new DataInputStream(new ByteArrayInputStream(buffer, key, position - key)).readUTF();
        }

        private void readHeader() throws IOException {
            if (intAt(require(4)) != MAGIC) {
                throw new IOException("Not a jTinyEmbed index file");
            }
            int version = intAt(require(4));
            if (version != VERSION) {
                throw new IOException("Unsupported index format version " + version);
            }
            if (intAt(require(4)) != model.dim() || intAt(require(4)) != model.fingerprint()) {
                throw new IOException("The index was created with a different model");
            }
        }

        private int intAt(int offset) {
            return buffer[offset] << 24 | (buffer[offset + 1] & 0xFF) << 16
                    | (buffer[offset + 2] & 0xFF) << 8 | buffer[offset + 3] & 0xFF;
        }

        /** Moves past the next bytes and returns where they start in the buffer. */
        private int require(int count) throws IOException {
            if (!available(count)) {
                throw incomplete();
            }
            position += count;
            return position - count;
        }

        /** Makes sure that the next bytes are in the buffer. Returns false if the stream ends before. */
        private boolean available(int count) throws IOException {
            if (end - position < count) {
                System.arraycopy(buffer, position, buffer, 0, end - position);
                end -= position;
                position = 0;
                while (end < count) {
                    int read = in.read(buffer, end, buffer.length - end);
                    if (read < 0) {
                        return false;
                    }
                    end += read;
                }
            }
            return true;
        }

        private static IOException incomplete() {
            return new IOException("Corrupt index: the file is incomplete");
        }
    }

    private static final class Entry {
        final String key;
        /** One byte per dimension, which is accurate enough and four times smaller than floats. */
        final byte[] vector;
        /** Brings the vector back to length 1, or 0 if it is all zeros. */
        final float scale;

        Entry(String key, byte[] vector, float scale) {
            this.key = key;
            this.vector = vector;
            this.scale = scale;
        }

        Entry(String key, double[] v) {
            if (key == null) {
                throw new NullPointerException("key");
            }
            this.key = key;
            vector = new byte[v.length];
            double max = largest(v);
            double squares = 0;
            for (int i = 0; max > 0 && i < v.length; i++) {
                vector[i] = (byte) Math.round(v[i] / max * Byte.MAX_VALUE);
                squares += vector[i] * vector[i];
            }
            scale = squares == 0 ? 0 : (float) (1 / Math.sqrt(squares));
        }
    }

    /** Collects the best matches for one query. */
    private static final class Search {
        final List<Match> matches = new ArrayList<>();
        private final int limit;
        private final int[] query;
        /** Undoes the scaling of the query, or 0 if it is all zeros. */
        private final double queryScale;

        Search(double[] v, int limit) {
            if (limit < 1) {
                throw new IllegalArgumentException("limit must be at least 1, not " + limit);
            }
            this.limit = limit;
            query = new int[v.length];
            double max = largest(v);
            // As precise as possible while the sum in score() still fits into an int.
            double steps = Math.min(Short.MAX_VALUE, Integer.MAX_VALUE / (128 * v.length));
            for (int i = 0; max > 0 && i < v.length; i++) {
                query[i] = (int) Math.round(v[i] / max * steps);
            }
            queryScale = max / steps;
        }

        /** Integers, because the JVM may not reorder sums of floats to make them faster. */
        float score(byte[] bytes, int offset, float scale) {
            if (scale == 0 || queryScale == 0) {
                return NO_SCORE; // no known word piece
            }
            int sum = 0;
            for (int i = 0; i < query.length; i++) {
                sum += query[i] * bytes[offset + i];
            }
            return (float) (sum * queryScale * scale);
        }

        boolean qualifies(float score) {
            return score > NO_SCORE && (matches.size() < limit || score > matches.get(limit - 1).score);
        }

        void add(String key, float score) {
            for (int i = 0; i < matches.size(); i++) {
                Match match = matches.get(i);
                if (match.key.equals(key)) {
                    if (match.score >= score) {
                        return;
                    }
                    matches.remove(i);
                    break;
                }
            }
            int position = matches.size();
            while (position > 0 && matches.get(position - 1).score < score) {
                position--;
            }
            matches.add(position, new Match(key, score));
            if (matches.size() > limit) {
                matches.remove(limit);
            }
        }
    }

    private static double largest(double[] v) {
        double max = 0;
        for (double x : v) {
            max = Math.max(max, Math.abs(x));
        }
        return max;
    }
}
