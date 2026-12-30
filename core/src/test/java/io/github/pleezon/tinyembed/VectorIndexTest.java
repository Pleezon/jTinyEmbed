/*
 * jTinyEmbed
 * Copyright (c) 2026 jTinyEmbed contributors
 * SPDX-License-Identifier: MIT
 */
package io.github.pleezon.tinyembed;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class VectorIndexTest {
    private Model2Vec model;
    private VectorIndex index;

    @BeforeEach
    void fill() throws IOException {
        model = Model2Vec.load(new ByteArrayInputStream(Model2VecTest.tinyModel()));
        index = new VectorIndex(model);
        index.add("mixed", "a?");
        index.add("both", "?");
        index.add("unknown", "x");
        index.add("both", "a");
        index.add("\u00e4 \ud83d\ude00", "a a ?");
    }

    @Test
    void ranksKeysByTheirBestText() {
        List<VectorIndex.Match> matches = index.search("a", 10);
        assertEquals(Arrays.asList("both", "\u00e4 \ud83d\ude00", "mixed"), keys(matches)); // "unknown" can't be found
        assertEquals(1, matches.get(0).score(), 0.01);
        for (int limit = 1; limit < 4; limit++) {
            assertEquals(keys(matches).subList(0, limit), keys(index.search("a", limit)));
        }
        assertEquals(new ArrayList<>(), index.search("x", 10));
        assertThrows(IllegalArgumentException.class, () -> index.search("a", 0));
    }

    @Test
    void removesAllTextsOfAKey() {
        assertTrue(index.remove("both"));
        assertFalse(index.remove("both"));
        assertEquals(3, index.size());
        assertEquals("\u00e4 \ud83d\ude00", index.search("a", 1).get(0).key());
    }

    @Test
    void givesTheSameResultsFromAFile() throws IOException {
        byte[] file = save(index);
        VectorIndex loaded = VectorIndex.load(model, new ByteArrayInputStream(file));
        assertEquals(index.size(), loaded.size());
        assertArrayEquals(file, save(loaded));
        for (String query : new String[] {"a", "?", "b", "x"}) {
            String expected = index.search(query, 2).toString();
            assertEquals(expected, loaded.search(query, 2).toString());
            assertEquals(expected,
                    VectorIndex.search(model, new ByteArrayInputStream(file), query, 2).toString());
        }
    }

    @Test
    void writesEntryByEntry() throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        VectorIndex.Writer writer = new VectorIndex.Writer(model, out);
        writer.add("key", "a");
        writer.finish();
        VectorIndex same = new VectorIndex(model);
        same.add("key", "a");
        assertArrayEquals(save(same), out.toByteArray());
    }

    @Test
    void appendsToAFile(@TempDir Path folder) throws IOException {
        Path file = folder.resolve("test.idx");
        String[][] sections = {{"a?"}, {}, {"?", "a a ?"}, {"a"}};
        VectorIndex expected = new VectorIndex(model);
        for (String[] texts : sections) {
            try (OutputStream out = Files.newOutputStream(file, StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
                VectorIndex.Writer writer = new VectorIndex.Writer(model, out);
                for (String text : texts) {
                    writer.add(text, text);
                    expected.add(text, text);
                }
                writer.finish();
            }
        }
        byte[] bytes = Files.readAllBytes(file);
        assertArrayEquals(save(expected), save(VectorIndex.load(model, new ByteArrayInputStream(bytes))));
        assertEquals(expected.search("a", 9).toString(),
                VectorIndex.search(model, new ByteArrayInputStream(bytes), "a", 9).toString());
        assertRejected(model, Arrays.copyOf(bytes, bytes.length - 1)); // interrupted while appending
        assertRejected(model, Arrays.copyOf(bytes, bytes.length + 1)); // something else at the end
    }

    @Test
    void readsEntriesAcrossBlocks() throws IOException {
        VectorIndex large = new VectorIndex(model);
        for (int i = 0; i < 3000; i++) {
            large.add("key " + i, i % 2 == 0 ? "?" : "a?");
            if (i % 1000 == 0) {
                char[] longest = new char[65535];
                Arrays.fill(longest, (char) ('a' + i / 1000));
                large.add(new String(longest), "a a ?");
            }
        }
        large.add("last", "a");
        byte[] file = save(large);
        InputStream slow = new FilterInputStream(new ByteArrayInputStream(file)) {
            @Override
            public int read(byte[] bytes, int offset, int length) throws IOException {
                return super.read(bytes, offset, Math.min(length, 7)); // like a network connection
            }
        };
        String expected = large.search("a", 2000).toString();
        assertEquals("last", large.search("a", 1).get(0).key());
        assertEquals(expected, VectorIndex.search(model, new ByteArrayInputStream(file), "a", 2000).toString());
        assertEquals(expected, VectorIndex.search(model, slow, "a", 2000).toString());
        assertArrayEquals(file, save(VectorIndex.load(model, new ByteArrayInputStream(file))));
    }

    @Test
    void rejectsBrokenFiles() throws IOException {
        byte[] good = save(index);
        for (int length = 0; length < good.length; length++) {
            assertRejected(model, Arrays.copyOf(good, length));
        }
        for (int position : new int[] {0, 7, 11, 16}) { // format, version, dimensions, entry marker
            byte[] bad = good.clone();
            bad[position] ^= 8;
            assertRejected(model, bad);
        }
        byte[] otherModel = Model2VecTest.tinyModel();
        otherModel[otherModel.length - 1] ^= 1;
        assertRejected(Model2Vec.load(new ByteArrayInputStream(otherModel)), good);
    }

    private static void assertRejected(Model2Vec model, byte[] file) {
        assertThrows(IOException.class, () -> VectorIndex.load(model, new ByteArrayInputStream(file)));
        assertThrows(IOException.class, () -> VectorIndex.search(model, new ByteArrayInputStream(file), "a", 1));
    }

    private static byte[] save(VectorIndex index) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        index.save(out);
        return out.toByteArray();
    }

    private static List<String> keys(List<VectorIndex.Match> matches) {
        List<String> keys = new ArrayList<>();
        for (VectorIndex.Match match : matches) {
            keys.add(match.key());
        }
        return keys;
    }
}
