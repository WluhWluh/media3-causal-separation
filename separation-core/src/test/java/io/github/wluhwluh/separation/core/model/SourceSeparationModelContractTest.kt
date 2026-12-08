package io.github.wluhwluh.separation.core.model

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SourceSeparationModelContractTest {

    @Test
    fun `frozen v7 contract constants and host-provided pinned spec preserve contract alignment`() {
        assertEquals(
            "causal-bs-tfc-tdf-v7",
            CausalBand5ModelContract.CONTRACT_KEY,
        )
        assertEquals(
            "0354b8cf4284a71f3b61c69bb74bec8cb4c60331a9025c6bfd34301f12fd3d2c",
            CausalBand5ModelContract.CONTRACT_ID,
        )
        assertEquals(44_100, CausalBand5ModelContract.SAMPLE_RATE_HZ)
        assertEquals(4_096, CausalBand5ModelContract.BLOCK_SAMPLES)
        assertEquals(1_536, CausalBand5ModelContract.WOLA_DELAY_SAMPLES)
        assertArrayEquals(intArrayOf(1, 8, 1_024, 4), CausalBand5ModelContract.INPUT_PACKED_SHAPE)
        assertArrayEquals(intArrayOf(1, 8, 128, 4), CausalBand5ModelContract.INPUT_ENV_SHAPE)
        assertArrayEquals(intArrayOf(1, 221_184), CausalBand5ModelContract.INPUT_CACHE_SHAPE)
        assertArrayEquals(intArrayOf(1, 8, 1_024, 4), CausalBand5ModelContract.OUTPUT_VOCAL_SHAPE)
        assertArrayEquals(intArrayOf(1, 221_184), CausalBand5ModelContract.OUTPUT_CACHE_SHAPE)
        assertEquals(
            16 * 1024 * 1024,
            CausalBand5ModelContract.MAX_CACHE_FLOAT_COUNT,
        )

        val hostSpec = PinnedReleaseModelSpec(
            modelId = "pool539-200k-fp16",
            contractId = CausalBand5ModelContract.CONTRACT_ID,
            releaseTag = "v1.0.0",
            assetFileName = "pool539-200k-fp16.tflite",
            primaryUrl = "https://example.com/models/v1.0.0/pool539-200k-fp16.tflite",
            expectedByteSize = 2_608_148L,
            expectedSha256 = "8ee06e8d67d803c30f4068b4267abfc7517fee0b1ece410e10da95f8b247ecd2",
        )
        assertEquals(CausalBand5ModelContract.CONTRACT_ID, hostSpec.contractId)
        assertEquals("pool539-200k-fp16", hostSpec.modelId)
    }

    @Test
    fun `missing model is unavailable for a session`() {
        assertFalse(LocalModelState.Missing.isAvailableForSession)
    }

    @Test
    fun `hash mismatch and unpinned modes remain available for a session`() {
        val mismatch = LocalModelState.Present(
            file = File("model.tflite"),
            byteSize = 12L,
            sha256 = "deadbeef",
            hashMatchStatus = HashMatchStatus.MISMATCH_WITH_PINNED,
        )
        val unpinned = LocalModelState.Present(
            file = File("model.tflite"),
            byteSize = 12L,
            sha256 = "deadbeef",
            hashMatchStatus = HashMatchStatus.NO_PINNED_SPEC,
        )

        assertTrue(mismatch.isAvailableForSession)
        assertTrue(unpinned.isAvailableForSession)
    }

    @Test
    fun `transfer state preserves source progress and structured failure reason`() {
        val transferring = ModelTransferState.Transferring(
            source = ModelTransferSource.OFFICIAL,
            usingMirror = true,
            downloadedBytes = 128L,
            totalBytes = 256L,
        )

        assertEquals(ModelTransferSource.OFFICIAL, transferring.source)
        assertTrue(transferring.usingMirror)
        assertEquals(128L, transferring.downloadedBytes)
        assertEquals(256L, transferring.totalBytes)

        val failed = ModelTransferState.LastTransferFailed(
            source = ModelTransferSource.CUSTOM_URL,
            reason = ModelTransferFailureReason.HTTP_ERROR,
            httpStatusCode = 404,
            detail = "HTTP 404",
        )

        assertEquals(ModelTransferSource.CUSTOM_URL, failed.source)
        assertEquals(ModelTransferFailureReason.HTTP_ERROR, failed.reason)
        assertEquals(404, failed.httpStatusCode)
        assertEquals("HTTP 404", failed.detail)
    }
}
