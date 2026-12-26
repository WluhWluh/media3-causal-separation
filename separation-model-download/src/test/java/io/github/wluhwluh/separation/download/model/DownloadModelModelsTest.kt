package io.github.wluhwluh.separation.download.model

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DownloadModelModelsTest {

    @Test
    fun `host-provided pinned spec aligns with core contract`() {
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
