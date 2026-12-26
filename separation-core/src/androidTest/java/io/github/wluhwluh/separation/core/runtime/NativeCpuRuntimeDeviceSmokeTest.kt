package io.github.wluhwluh.separation.core.runtime

import android.os.Build
import android.os.Process
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.SeparationModelSource
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

@RunWith(AndroidJUnit4::class)
class NativeCpuRuntimeDeviceSmokeTest {

    @Test
    fun fileAndInMemoryBufferInferenceAndContractPreflight() = runBlocking {
        val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
        val provider = NativeCpuRuntimeProvider()

        val stagedPrimary = PRIMARY_CANDIDATE_NAMES
            .map { File(targetContext.cacheDir, it) }
            .firstOrNull { it.isFile && it.length() > 0L }
        assumeTrue(
            "Stage a causal-bs-locorg-v2 custom .tflite in ${targetContext.cacheDir.absolutePath} to run device smoke test",
            stagedPrimary != null,
        )
        val primaryFile = stagedPrimary!!

        val truncatedFile = File(targetContext.cacheDir, "truncated_bad_model.tflite")
        try {
            // 1. Verify file-backed session creation and multi-slot inference.
            exerciseMultiSlotSession(provider, SeparationModelSource.fromFile(primaryFile), "file:${primaryFile.name}")

            // 2. Verify in-memory buffer session creation (JNI nativeCreateFromBuffer) and exact bit-for-bit parity.
            val primaryBytes = primaryFile.readBytes()
            exerciseMultiSlotSession(
                provider,
                SeparationModelSource.fromBytes { primaryBytes },
                "buffer:${primaryFile.name}",
            )
            verifyFileVsBufferBitExactParity(provider, primaryFile, primaryBytes)

            // 3. Exercise secondary staged custom models (e.g. V2d_w8only or FP32) if present.
            for (extraName in EXTRA_VALID_NAMES) {
                val extra = File(targetContext.cacheDir, extraName)
                if (extra.isFile && extra.absolutePath != primaryFile.absolutePath) {
                    val extraBytes = extra.readBytes()
                    exerciseMultiSlotSession(
                        provider,
                        SeparationModelSource.fromBytes { extraBytes },
                        "buffer:$extraName",
                    )
                    verifyFileVsBufferBitExactParity(provider, extra, extraBytes)
                }
            }

            // 4. Verify truncated payloads fail preflight cleanly on both file and buffer paths.
            val truncatedBytes = primaryBytes.copyOf(128)
            truncatedFile.writeBytes(truncatedBytes)
            for (failedSession in listOf(
                provider.createSession(truncatedFile),
                provider.createSession(truncatedBytes),
            )) {
                assertTrue("Expected preflight failure on truncated model", failedSession.isFailure)
                val failure = failedSession.exceptionOrNull() as? SessionCreationException
                assertEquals(SessionCreationFailureReason.INVALID_TFLITE_FORMAT, failure?.reason)
            }

            // 5. Verify legacy v2, legacy v1 (L=0), and official-preset models are rejected cleanly on device.
            for (rejectedName in listOf(LEGACY_V2_FILE_NAME, LEGACY_V1_LA0_FILE_NAME, OFFICIAL_PRESET_FILE_NAME)) {
                val stagedRejected = File(targetContext.cacheDir, rejectedName)
                if (stagedRejected.isFile) {
                    val rejectedSession = provider.createSession(stagedRejected)
                    assertTrue("Expected preflight rejection for $rejectedName", rejectedSession.isFailure)
                    val rejErr = rejectedSession.exceptionOrNull() as? SessionCreationException
                    assertEquals(
                        "Expected MODEL_CONTRACT_MISMATCH for $rejectedName, got ${rejErr?.reason}: ${rejErr?.message}",
                        SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH,
                        rejErr?.reason,
                    )
                    Log.i(TAG, "[${currentProcessAbi()}] Preflight cleanly rejected $rejectedName: ${rejErr?.message}")
                }
            }
        } finally {
            truncatedFile.delete()
            provider.release()
        }
    }

    private suspend fun verifyFileVsBufferBitExactParity(
        provider: SourceSeparationRuntimeProvider,
        modelFile: File,
        modelBytes: ByteArray,
    ) {
        val fileSession = provider.createSession(modelFile, numThreads = 2).getOrThrow() as NativeCpuInferenceSession
        val bufSession = provider.createSession(modelBytes, numThreads = 2).getOrThrow() as NativeCpuInferenceSession
        try {
            assertEquals(1, fileSession.executionPlanNodes())
            assertEquals(1, bufSession.executionPlanNodes())
            assertEquals(fileSession.isFp16InferenceActive(), bufSession.isFp16InferenceActive())

            val stereoFloats = BsLocoRgModelContract.BLOCK_SAMPLES * 2
            val stereoBytes = stereoFloats * Float.SIZE_BYTES
            val inDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val vfDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val afDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val vbDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val abDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())

            val inFb = inDirect.asFloatBuffer()
            for (i in 0 until stereoFloats) {
                inFb.put(i, 0.25f * kotlin.math.sin(i * 0.0041f))
            }

            repeat(3) {
                assertFalse(fileSession.processPairBlock44kDirect(0, inDirect, vfDirect, afDirect))
                assertFalse(bufSession.processPairBlock44kDirect(0, inDirect, vbDirect, abDirect))
                val vf = FloatArray(stereoFloats).also { vfDirect.asFloatBuffer().get(it) }
                val vb = FloatArray(stereoFloats).also { vbDirect.asFloatBuffer().get(it) }
                val af = FloatArray(stereoFloats).also { afDirect.asFloatBuffer().get(it) }
                val ab = FloatArray(stereoFloats).also { abDirect.asFloatBuffer().get(it) }
                assertTrue("File vs buffer vocal mismatch on ${modelFile.name}", vf.contentEquals(vb))
                assertTrue("File vs buffer accomp mismatch on ${modelFile.name}", af.contentEquals(ab))
            }
            Log.i(TAG, "[${currentProcessAbi()}] Bit-exact file vs buffer parity PASS: ${modelFile.name}")
        } finally {
            fileSession.close()
            bufSession.close()
        }
    }

    private suspend fun exerciseMultiSlotSession(
        provider: SourceSeparationRuntimeProvider,
        modelSource: SeparationModelSource,
        label: String,
    ) {
        val abi = currentProcessAbi()
        val expectedThreads = NativeCpuRuntimeProvider.recommendedCpuThreads(
            Runtime.getRuntime().availableProcessors(),
        )
        val session = provider.createSession(modelSource, numThreads = null).getOrThrow()
        val cpuSession = session as? NativeCpuInferenceSession
        assertNotNull("Expected NativeCpuInferenceSession implementation", cpuSession)
        cpuSession!!
        try {
            assertEquals("Unexpected CPU thread count on $abi", expectedThreads, cpuSession.actualCpuThreads)
            assertEquals("Expected single XNNPACK partition", 1, cpuSession.executionPlanNodes())
            assertEquals(NativeCpuInferenceSession.ENV_FLOAT_COUNT, cpuSession.envFloatCount())
            assertEquals(BsLocoRgModelContract.CACHE_FLOAT_COUNT, cpuSession.cacheFloatCount())
            Log.i(
                TAG,
                "[$abi] NativeCpuInferenceSession ready: threads=${cpuSession.actualCpuThreads} nodes=${cpuSession.executionPlanNodes()} fp16=${cpuSession.isFp16InferenceActive()} source=$label",
            )

            val packedInput = FloatArray(NativeCpuInferenceSession.PACKED_FLOAT_COUNT)
            val envInput = FloatArray(NativeCpuInferenceSession.ENV_FLOAT_COUNT)
            val vocalOutput = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)

            cpuSession.runPair(0, packedInput, envInput, vocalOutput)
            assertTrue("Non-finite sample in 1P vocalOutput", vocalOutput.all { it.isFinite() })

            val stereoBytes = BsLocoRgModelContract.BLOCK_SAMPLES * 2 * Float.SIZE_BYTES
            val inDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val vDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val aDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            cpuSession.resetCaches()
            cpuSession.primePairHistory44kDirect(0, inDirect, 0, BsLocoRgModelContract.WOLA_DELAY_SAMPLES)
            val recovered = cpuSession.processPairBlock44kDirect(0, inDirect, vDirect, aDirect)
            assertFalse("Unexpected non-finite recovery on silent direct block", recovered)

            cpuSession.configurePairCount(3)
            for (p in 0 until 3) {
                packedInput[0] = (p + 1) * 0.05f
                cpuSession.runPair(p, packedInput, envInput, vocalOutput)
                assertTrue("Non-finite sample in 3P slot $p", vocalOutput.all { it.isFinite() })
            }
            cpuSession.resetPairCache(1)
            cpuSession.runPair(1, packedInput, envInput, vocalOutput)
            assertTrue("Non-finite sample after resetPairCache(1)", vocalOutput.all { it.isFinite() })

            cpuSession.configurePairCount(6)
            for (p in 0 until 6) {
                packedInput[0] = (p + 1) * 0.02f
                cpuSession.runPair(p, packedInput, envInput, vocalOutput)
                assertTrue("Non-finite sample in 6P slot $p", vocalOutput.all { it.isFinite() })
            }

            cpuSession.configurePairCount(1)
            cpuSession.resetCaches()
            cpuSession.runPair(0, packedInput, envInput, vocalOutput)
            assertTrue("Non-finite sample after shrink to 1P", vocalOutput.all { it.isFinite() })
        } finally {
            cpuSession.close()
        }
    }

    private fun currentProcessAbi(): String {
        val abis = if (Process.is64Bit()) Build.SUPPORTED_64_BIT_ABIS else Build.SUPPORTED_32_BIT_ABIS
        return abis.firstOrNull() ?: Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"
    }

    companion object {
        private const val TAG = "NativeCpuSmokeTest"
        private val PRIMARY_CANDIDATE_NAMES = listOf(
            "flagship-200kT-custom-v2d-w8only.tflite",
            "bs-locorg-la4-200kT-custom-fp16.tflite",
            "flagship-200kT-custom-fp16.tflite",
        )
        private val EXTRA_VALID_NAMES = listOf(
            "flagship-200kT-custom-v2d-w8only.tflite",
            "bs-locorg-la4-200kT-custom-fp16.tflite",
            "bs-locorg-la4-200kT-custom-fp32.tflite",
        )
        private const val LEGACY_V2_FILE_NAME = "pool539-200k-fp16.tflite"
        private const val LEGACY_V1_LA0_FILE_NAME = "unified-200kT-p3-custom-fp16.tflite"
        private const val OFFICIAL_PRESET_FILE_NAME = "bs-locorg-la4-200kT-official-fp16.tflite"
    }
}
