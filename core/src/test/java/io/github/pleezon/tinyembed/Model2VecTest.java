/*
 * jTinyEmbed
 * Copyright (c) 2026 jTinyEmbed contributors
 * SPDX-License-Identifier: MIT
 */
package io.github.pleezon.tinyembed;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class Model2VecTest {
    @Test
    void cosineSimilarity() {
        double[] x = {2, 0};
        assertEquals(1, Model2Vec.cosineSimilarity(x, new double[] {5, 0}), 1e-12);
        assertEquals(0, Model2Vec.cosineSimilarity(x, new double[] {0, 1}), 1e-12);
        assertEquals(-1, Model2Vec.cosineSimilarity(x, new double[] {-1, 0}), 1e-12);
        assertEquals(0, Model2Vec.cosineSimilarity(x, new double[2]), 0);
        assertThrows(IllegalArgumentException.class, () -> Model2Vec.cosineSimilarity(x, new double[3]));
    }

    @Test
    void choosesMostProbablePieces() throws IOException {
        Model2Vec tiny = Model2Vec.load(new ByteArrayInputStream(tinyModel()));
        assertEquals(Arrays.asList(0, 1, 2), tiny.pieceIds("AB?"));  // "ab" as one piece is less probable
        assertEquals(Arrays.asList(0), tiny.pieceIds("a"));
        assertArrayEquals(new double[] {0.6, -0.8}, tiny.encode("a"), 1e-9);
        assertArrayEquals(new double[2], tiny.encode("x"), 0);
        assertArrayEquals(new double[][] {tiny.encode("a"), tiny.encode("b")}, tiny.encode(Arrays.asList("a", "b")));
    }

    @Test
    void namesMissingArtifact() {
        IOException e = assertThrows(FileNotFoundException.class, () -> Model2Vec.load("xx"));
        assertTrue(e.getMessage().contains("jtinyembed-model-xx"), e.getMessage());
    }

    @Test
    void rejectsBrokenFiles() throws IOException {
        byte[] good = tinyModel();
        for (int length = 0; length < good.length; length++) {
            byte[] cut = Arrays.copyOf(good, length);
            assertThrows(IOException.class, () -> Model2Vec.load(new ByteArrayInputStream(cut)));
        }
        good[7] = 9;
        assertThrows(IOException.class, () -> Model2Vec.load(new ByteArrayInputStream(good)));
    }

    static byte[] tinyModel() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        DataOutputStream out = new DataOutputStream(bytes);
        out.writeBytes("JM2V");
        for (int i : new int[] {2, 4, 2}) {
            out.writeInt(i);
        }
        for (String piece : new String[] {"\u2581a", "b", "\u2581?", "\u2581ab"}) {
            byte[] utf8 = piece.getBytes(StandardCharsets.UTF_8);
            out.writeShort(utf8.length);
            out.write(utf8);
        }
        for (float score : new float[] {-1, -2, -1, -4}) {
            out.writeFloat(score);
        }
        for (float scale : new float[] {0.5f, 1, 1, 1}) {
            out.writeFloat(scale);
        }
        out.write(new byte[] {0x3C, 0x11, 0x11, 0x11}); // 3 and -4, then ones
        return bytes.toByteArray();
    }
}
