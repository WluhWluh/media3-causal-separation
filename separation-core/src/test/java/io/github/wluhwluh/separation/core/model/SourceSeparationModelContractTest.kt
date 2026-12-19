package io.github.wluhwluh.separation.core.model

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SourceSeparationModelContractTest {

    @Test
    fun `frozen causal-bs-locorg-v1 contract constants and host-provided pinned spec preserve alignment`() {
        assertEquals(
            "causal-bs-locorg-v1",
            BsLocoRgModelContract.CONTRACT_KEY,
        )
        assertEquals(
            "4ec0cd5dafe8ec00c7fdd5172232aff15931962b94fef4bc8adf0c598913283d",
            BsLocoRgModelContract.CONTRACT_ID,
        )
        assertEquals(44_100, BsLocoRgModelContract.SAMPLE_RATE_HZ)
        assertEquals(4_096, BsLocoRgModelContract.BLOCK_SAMPLES)
        assertEquals(1_536, BsLocoRgModelContract.WOLA_DELAY_SAMPLES)
        assertEquals(40, BsLocoRgModelContract.ENV_BANDS)
        assertEquals(147_840, BsLocoRgModelContract.CACHE_FLOAT_COUNT)
        assertArrayEquals(intArrayOf(1, 8, 1_024, 4), BsLocoRgModelContract.INPUT_PACKED_SHAPE)
        assertArrayEquals(intArrayOf(1, 8, 40, 4), BsLocoRgModelContract.INPUT_ENV_SHAPE)
        assertArrayEquals(intArrayOf(1, 147_840), BsLocoRgModelContract.INPUT_CACHE_SHAPE)
        assertArrayEquals(intArrayOf(1, 8, 1_024, 4), BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE)
        assertArrayEquals(intArrayOf(1, 147_840), BsLocoRgModelContract.OUTPUT_CACHE_SHAPE)
        assertEquals(
            setOf("BsLocoRGMinGruScan", "BsLocoRGRope"),
            BsLocoRgModelContract.REQUIRED_CUSTOM_OPS,
        )
        assertEquals(22, BsLocoRgModelContract.ALLOWED_BUILTIN_OP_CODES.size)
        assertEquals(
            16 * 1024 * 1024,
            BsLocoRgModelContract.MAX_CACHE_FLOAT_COUNT,
        )

        val hostSpec = PinnedReleaseModelSpec(
            modelId = "bs-locorg-unified-200kT-custom-fp16",
            contractId = BsLocoRgModelContract.CONTRACT_ID,
            releaseTag = "v2.0.0",
            assetFileName = "unified-200kT-p3-custom-fp16.tflite",
            primaryUrl = "https://example.com/models/v2.0.0/unified-200kT-p3-custom-fp16.tflite",
            expectedByteSize = 2_649_928L,
            expectedSha256 = "5e425ce25227182c5a51db4931dcaa87881146c2cb0bce77879b3881818f1a45",
        )
        assertEquals(BsLocoRgModelContract.CONTRACT_ID, hostSpec.contractId)
        assertEquals("bs-locorg-unified-200kT-custom-fp16", hostSpec.modelId)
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
