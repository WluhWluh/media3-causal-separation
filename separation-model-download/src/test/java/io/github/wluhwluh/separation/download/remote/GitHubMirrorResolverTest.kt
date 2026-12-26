package io.github.wluhwluh.separation.download.remote

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GitHubMirrorResolverTest {

    private val resolver = GitHubMirrorResolver()

    @Test
    fun `github release url expands to direct plus four ordered mirrors`() {
        val primary = "https://github.com/WluhWluh/bs-locorg/releases/download/v2.0.0/unified-200kT-p3-custom-fp16.tflite"
        val candidates = resolver.resolve(primary)

        assertEquals(5, candidates.size)
        assertEquals(DownloadCandidate(primary, usingMirror = false), candidates[0])
        assertEquals(DownloadCandidate("https://ghfast.top/$primary", usingMirror = true), candidates[1])
        assertEquals(DownloadCandidate("https://gh-proxy.com/$primary", usingMirror = true), candidates[2])
        assertEquals(DownloadCandidate("https://ghgo.de5.net/$primary", usingMirror = true), candidates[3])
        assertEquals(DownloadCandidate("https://ghproxy.net/$primary", usingMirror = true), candidates[4])
        assertTrue(candidates.none { it.url.contains("/releases/latest") })
    }

    @Test
    fun `non github url stays direct without mirrors`() {
        val custom = "https://example.com/models/custom.tflite"
        val candidates = resolver.resolve(custom)

        assertEquals(1, candidates.size)
        assertFalse(candidates.single().usingMirror)
        assertEquals(custom, candidates.single().url)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `cleartext http url is rejected`() {
        resolver.resolve("http://github.com/WluhWluh/bs-locorg/model.tflite")
    }
}
