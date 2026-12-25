package io.github.wluhwluh.separation.core.model

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SourceSeparationModelContractTest {

    @Test
    fun `frozen causal-bs-locorg-v2 contract constants and host-provided pinned spec preserve alignment`() {
        assertEquals(
            "causal-bs-locorg-v2",
            BsLocoRgModelContract.CONTRACT_KEY,
        )
        assertEquals(
            "6f4866b762361211f919a93a8930eacb32eccac66fcb8d6ddcebebfe7f35a6fb",
            BsLocoRgModelContract.CONTRACT_ID,
        )
        assertEquals(
            "causal-bs-locorg-v2;la=4",
            BsLocoRgModelContract.REQUIRED_MODEL_DESCRIPTION,
        )
        assertEquals(44_100, BsLocoRgModelContract.SAMPLE_RATE_HZ)
        assertEquals(4_096, BsLocoRgModelContract.BLOCK_SAMPLES)
        assertEquals(1_536, BsLocoRgModelContract.WOLA_DELAY_SAMPLES)
        assertEquals(4, BsLocoRgModelContract.LOOKAHEAD_FRAMES)
        assertEquals(2_048, BsLocoRgModelContract.LOOKAHEAD_DELAY_SAMPLES)
        assertEquals(3_584, BsLocoRgModelContract.TOTAL_DELAY_SAMPLES)
        assertEquals(40, BsLocoRgModelContract.ENV_BANDS)
        assertEquals(189_184, BsLocoRgModelContract.CACHE_FLOAT_COUNT)
        assertArrayEquals(intArrayOf(1, 8, 1_024, 4), BsLocoRgModelContract.INPUT_PACKED_SHAPE)
        assertArrayEquals(intArrayOf(1, 8, 40, 4), BsLocoRgModelContract.INPUT_ENV_SHAPE)
        assertArrayEquals(intArrayOf(1, 189_184), BsLocoRgModelContract.INPUT_CACHE_SHAPE)
        assertArrayEquals(intArrayOf(1, 8, 1_024, 4), BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE)
        assertArrayEquals(intArrayOf(1, 189_184), BsLocoRgModelContract.OUTPUT_CACHE_SHAPE)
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
            modelId = "bs-locorg-la4-200kT-custom-fp16",
            contractId = BsLocoRgModelContract.CONTRACT_ID,
            releaseTag = "causal-bs-locorg-v2",
            assetFileName = "bs-locorg-la4-200kT-custom-fp16.tflite",
            primaryUrl = "https://github.com/WluhWluh/bss-tflite/releases/download/causal-bs-locorg-v2/bs-locorg-la4-200kT-custom-fp16.tflite",
            expectedByteSize = 2_664_928L,
            expectedSha256 = "858a2e44b312e84ac54f9bb912dfff82cd124a7908a0950bb0277886c8d664d9",
        )
        assertEquals(BsLocoRgModelContract.CONTRACT_ID, hostSpec.contractId)
        assertEquals("bs-locorg-la4-200kT-custom-fp16", hostSpec.modelId)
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
