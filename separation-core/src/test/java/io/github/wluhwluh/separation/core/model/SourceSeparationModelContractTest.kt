package io.github.wluhwluh.separation.core.model

import java.io.File
import java.nio.file.Files
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SourceSeparationModelContractTest {

    @Test
    fun `frozen causal-bs-locorg-v2 contract constants preserve alignment`() {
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
    }

    @Test
    fun `model source factories resolve file and in-memory bytes and fail cleanly on missing or empty`() = runBlocking {
        val tempDir = Files.createTempDirectory("model-source-test").toFile()
        try {
            val missingFile = File(tempDir, "missing.tflite")
            val missingErr = runCatching { SeparationModelSource.fromFile(missingFile).resolve() }
                .exceptionOrNull() as? SessionCreationException
            assertEquals(SessionCreationFailureReason.MODEL_FILE_MISSING, missingErr?.reason)

            val presentFile = File(tempDir, "present.tflite").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
            val resolvedFile = SeparationModelSource.fromFile(presentFile).resolve()
            assertTrue(resolvedFile is ResolvedModelPayload.FilePath)
            assertEquals(presentFile, (resolvedFile as ResolvedModelPayload.FilePath).file)

            val resolvedBytes = SeparationModelSource.fromBytes { byteArrayOf(5, 6, 7, 8) }.resolve()
            assertTrue(resolvedBytes is ResolvedModelPayload.InMemoryBytes)
            assertArrayEquals(
                byteArrayOf(5, 6, 7, 8),
                (resolvedBytes as ResolvedModelPayload.InMemoryBytes).bytes,
            )

            val emptyErr = runCatching { SeparationModelSource.fromBytes { ByteArray(0) }.resolve() }
                .exceptionOrNull() as? SessionCreationException
            assertEquals(SessionCreationFailureReason.INVALID_TFLITE_FORMAT, emptyErr?.reason)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
