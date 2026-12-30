/*
 * jTinyEmbed
 * Copyright (c) 2026 jTinyEmbed contributors
 * SPDX-License-Identifier: MIT
 */
package io.github.pleezon.tinyembed;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.List;
import java.util.Properties;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/** Runs in every model module, against the model of that module. */
class ModelTest {
    private static final String NAME = System.getProperty("model.name");
    private static final List<String> LANGUAGES = Arrays.asList(NAME.split("-"));

    private static Model2Vec model;

    @BeforeAll
    static void load() throws IOException {
        model = Model2Vec.load(NAME);
    }

    /** The reference data is written by tools/build_model.py, using the official Python library. */
    @Test
    void matchesOfficialLibrary() throws IOException {
        Properties cases = new Properties();
        try (InputStream in = getClass().getResourceAsStream("/reference.properties")) {
            cases.load(in);
        }
        int count = Integer.parseInt(cases.getProperty("count"));
        assertTrue(count > 10);
        for (int i = 0; i < count; i++) {
            String text = cases.getProperty(i + ".text");
            assertEquals(cases.getProperty(i + ".ids"), model.pieceIds(text).toString(), text);
            double[] expected = Arrays.stream(cases.getProperty(i + ".vector").split(" "))
                    .mapToDouble(Double::parseDouble).toArray();
            assertArrayEquals(expected, model.encode(text), 1e-6, text);
        }
    }

    @Test
    void ignoresCase() {
        assertArrayEquals(model.encode("password \u00f6ffnen"), model.encode("PassWord \u00d6FFNEN"));
    }

    @Test
    void findsEnglishByMeaning() {
        assumeTrue(LANGUAGES.contains("en"));
        assertEquals("reset your password", bestTopic("I forgot my login"));
        assertEquals("shipping costs", bestTopic("how much does delivery cost"));
    }

    @Test
    void findsEnglishWithGerman() {
        assumeTrue(LANGUAGES.contains("en") && LANGUAGES.contains("de"));
        assertEquals("opening hours", bestTopic("Wann habt ihr ge\u00f6ffnet?"));
        assertEquals("shipping costs", bestTopic("Wie viel kostet der Versand?"));
    }

    @Test
    void indexAgreesWithExactSimilarity() {
        String[] texts = {"password", "shipping costs", "track your order", "Karte anzeigen", "opening hours", "zoom 2x"};
        VectorIndex index = new VectorIndex(model);
        for (String text : texts) {
            index.add(text, text);
        }
        for (String query : texts) {
            List<VectorIndex.Match> matches = index.search(query, texts.length);
            assertEquals(texts.length, matches.size());
            assertEquals(query, matches.get(0).key());
            for (VectorIndex.Match match : matches) {
                double exact = Model2Vec.cosineSimilarity(model.encode(query), model.encode(match.key()));
                assertEquals(exact, match.score(), 0.005, query + " / " + match.key());
            }
        }
    }

    private static String bestTopic(String query) {
        String best = null;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (String topic : new String[] {"reset your password", "track your order", "cancel a subscription",
            "contact support", "change the language", "delete your account", "download an invoice",
            "shipping costs", "opening hours"}) {
            double score = Model2Vec.cosineSimilarity(model.encode(query), model.encode(topic));
            if (score > bestScore) {
                best = topic;
                bestScore = score;
            }
        }
        return best;
    }
}
