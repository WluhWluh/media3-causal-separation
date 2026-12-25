package io.github.wluhwluh.separation.core.runtime

import android.net.Uri
import android.os.Build
import android.os.Process
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.core.repository.RealSourceSeparationModelRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

@RunWith(AndroidJUnit4::class)
class NativeCpuRuntimeDeviceSmokeTest {

    @Test
    fun downloadImportSelfHealAndMultiSlotNativeInference() = runBlocking {
        val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
        val provider = NativeCpuRuntimeProvider()
        val repository = RealSourceSeparationModelRepository(
            context = targetContext,
            pinnedSpec = TEST_OFFICIAL_SPEC,
        )

        repository.deleteLocalModel()
        val initialModelState = withContext(Dispatchers.Main) { repository.inspectLocalModel() }
        assertEquals(LocalModelState.Missing, initialModelState)

        val stagedFp16 = File(targetContext.cacheDir, TEST_OFFICIAL_SPEC.assetFileName)
        val primaryResult = if (stagedFp16.isFile && stagedFp16.length() == TEST_OFFICIAL_SPEC.expectedByteSize) {
            repository.importLocalModel(Uri.fromFile(stagedFp16))
        } else {
            repository.downloadOfficialModel()
        }
        assertTrue("FP16 model acquisition failed: ${primaryResult.exceptionOrNull()}", primaryResult.isSuccess)
        val downloadedState = primaryResult.getOrThrow()
        assertEquals(HashMatchStatus.MATCHES_PINNED, downloadedState.hashMatchStatus)
        assertEquals(TEST_OFFICIAL_SPEC.expectedByteSize, downloadedState.byteSize)
        assertEquals(targetContext.noBackupFilesDir, downloadedState.file.parentFile?.parentFile)
        assertEquals(ModelTransferState.Idle, repository.transferState.value)

        exerciseMultiSlotSession(provider, downloadedState.file)

        val backupFp16File = File(targetContext.cacheDir, "smoke_backup_fp16.tflite")
        val truncatedFile = File(targetContext.cacheDir, "truncated_bad_model.tflite")
        try {
            downloadedState.file.copyTo(backupFp16File, overwrite = true)

            val stagedFp32 = File(targetContext.cacheDir, FP32_FILE_NAME)
            if (stagedFp32.isFile && stagedFp32.length() == FP32_BYTE_SIZE) {
                val fp32Import = repository.importLocalModel(Uri.fromFile(stagedFp32))
                assertTrue("FP32 import failed: ${fp32Import.exceptionOrNull()}", fp32Import.isSuccess)
                val fp32State = fp32Import.getOrThrow()
                assertEquals(HashMatchStatus.MISMATCH_WITH_PINNED, fp32State.hashMatchStatus)
                assertEquals(FP32_BYTE_SIZE, fp32State.byteSize)
                assertEquals(FP32_SHA256, fp32State.sha256)
                assertTrue(fp32State.isAvailableForSession)
                exerciseMultiSlotSession(provider, fp32State.file)
            }

            truncatedFile.writeBytes(backupFp16File.readBytes().copyOf(128))
            val corruptedImport = repository.importLocalModel(Uri.fromFile(truncatedFile))
            assertTrue("Corrupted import should pass size guard", corruptedImport.isSuccess)

            val failedSession = provider.createSession(corruptedImport.getOrThrow().file)
            assertTrue("Expected preflight failure on truncated model", failedSession.isFailure)
            val failure = failedSession.exceptionOrNull() as? SessionCreationException
            assertEquals(SessionCreationFailureReason.INVALID_TFLITE_FORMAT, failure?.reason)

            // Verify real legacy v2, legacy v1 (L=0), and official-preset BS-LocoRG models are rejected cleanly on device.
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
                    if (rejectedName == LEGACY_V1_LA0_FILE_NAME) {
                        assertTrue(
                            "Expected Model.description rejection for $rejectedName, got: ${rejErr?.message}",
                            rejErr?.message?.contains("Model.description") == true,
                        )
                    }
                    Log.i(TAG, "[${currentProcessAbi()}] Preflight cleanly rejected $rejectedName: ${rejErr?.message}")
                }
            }

            val recoveredImport = repository.importLocalModel(Uri.fromFile(backupFp16File))
            assertTrue("Recovery FP16 import failed", recoveredImport.isSuccess)
            val recoveredState = recoveredImport.getOrThrow()
            assertEquals(HashMatchStatus.MATCHES_PINNED, recoveredState.hashMatchStatus)
            exerciseMultiSlotSession(provider, recoveredState.file)
        } finally {
            backupFp16File.delete()
            truncatedFile.delete()
            provider.release()
        }

        repository.deleteLocalModel()
        assertEquals(LocalModelState.Missing, repository.inspectLocalModel())
        assertFalse(downloadedState.file.exists())
    }

    private suspend fun exerciseMultiSlotSession(
        provider: SourceSeparationRuntimeProvider,
        modelFile: File,
    ) {
        val abi = currentProcessAbi()
        val expectedThreads = NativeCpuRuntimeProvider.recommendedCpuThreads(
            Runtime.getRuntime().availableProcessors(),
        )
        val session = provider.createSession(modelFile, numThreads = null).getOrThrow()
        val cpuSession = session as? NativeCpuInferenceSession
        assertNotNull("Expected NativeCpuInferenceSession implementation", cpuSession)
        cpuSession!!
        try {
            assertEquals("Unexpected CPU thread count on $abi", expectedThreads, cpuSession.actualCpuThreads)
            assertTrue("Expected non-empty execution plan", cpuSession.executionPlanNodes() >= 1)
            assertEquals(NativeCpuInferenceSession.ENV_FLOAT_COUNT, cpuSession.envFloatCount())
            assertEquals(BsLocoRgModelContract.CACHE_FLOAT_COUNT, cpuSession.cacheFloatCount())
            Log.i(
                TAG,
                "[$abi] NativeCpuInferenceSession ready: threads=${cpuSession.actualCpuThreads} nodes=${cpuSession.executionPlanNodes()} fp16=${cpuSession.isFp16InferenceActive()} model=${modelFile.name}",
            )

            val packedInput = FloatArray(NativeCpuInferenceSession.PACKED_FLOAT_COUNT)
            val envInput = FloatArray(NativeCpuInferenceSession.ENV_FLOAT_COUNT)
            val vocalOutput = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)

            // 1P stereo baseline (tensor API)
            cpuSession.runPair(0, packedInput, envInput, vocalOutput)
            assertTrue("Non-finite sample in 1P vocalOutput", vocalOutput.all { it.isFinite() })

            // Direct ByteBuffer integrated C++ SIMD block DSP smoke
            val stereoBytes = BsLocoRgModelContract.BLOCK_SAMPLES * 2 * Float.SIZE_BYTES
            val inDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val vDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            val aDirect = ByteBuffer.allocateDirect(stereoBytes).order(ByteOrder.nativeOrder())
            cpuSession.resetCaches()
            cpuSession.primePairHistory44kDirect(0, inDirect, 0, BsLocoRgModelContract.WOLA_DELAY_SAMPLES)
            val recovered = cpuSession.processPairBlock44kDirect(0, inDirect, vDirect, aDirect)
            assertFalse("Unexpected non-finite recovery on silent direct block", recovered)

            // Expand 1P -> 3P (5.1) -> resetPairCache(1) -> 6P (7.1.4) -> shrink back to 1P without rebuild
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
        private const val FP32_FILE_NAME = "bs-locorg-la4-200kT-custom-fp32.tflite"
        private const val FP32_BYTE_SIZE = 5_110_828L
        private const val FP32_SHA256 = "202eade17f2cc28ff44ecdbbe0d24dafa908288c3e7e84a32aa0d6d4cc78e515"
        private const val LEGACY_V2_FILE_NAME = "pool539-200k-fp16.tflite"
        private const val LEGACY_V1_LA0_FILE_NAME = "unified-200kT-p3-custom-fp16.tflite"
        private const val OFFICIAL_PRESET_FILE_NAME = "bs-locorg-la4-200kT-official-fp16.tflite"

        private val TEST_OFFICIAL_SPEC = PinnedReleaseModelSpec(
            modelId = "bs-locorg-la4-200kT-custom-fp16",
            contractId = BsLocoRgModelContract.CONTRACT_ID,
            releaseTag = "causal-bs-locorg-v2",
            assetFileName = "bs-locorg-la4-200kT-custom-fp16.tflite",
            primaryUrl = "https://github.com/WluhWluh/bss-tflite/releases/download/causal-bs-locorg-v2/bs-locorg-la4-200kT-custom-fp16.tflite",
            expectedByteSize = 2_664_928L,
            expectedSha256 = "858a2e44b312e84ac54f9bb912dfff82cd124a7908a0950bb0277886c8d664d9",
        )
    }
}
