package io.github.wluhwluh.separation.core.runtime

import android.net.Uri
import android.os.Build
import android.os.Process
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.wluhwluh.separation.core.model.CausalBand5ModelContract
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

        val officialDownload = repository.downloadOfficialModel()
        assertTrue("Official download failed: ${officialDownload.exceptionOrNull()}", officialDownload.isSuccess)
        val downloadedState = officialDownload.getOrThrow()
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
            assertEquals("Expected single fused XNNPACK execution plan node", 1, cpuSession.executionPlanNodes())
            Log.i(TAG, "[$abi] NativeCpuInferenceSession ready: threads=${cpuSession.actualCpuThreads} nodes=${cpuSession.executionPlanNodes()} model=${modelFile.name}")

            val packedInput = FloatArray(NativeCpuInferenceSession.PACKED_FLOAT_COUNT)
            val envInput = FloatArray(NativeCpuInferenceSession.ENV_FLOAT_COUNT)
            val vocalOutput = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)

            // 1P stereo baseline
            cpuSession.runPair(0, packedInput, envInput, vocalOutput)
            assertTrue("Non-finite sample in 1P vocalOutput", vocalOutput.all { it.isFinite() })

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
        private const val FP32_FILE_NAME = "pool539-200k-fp32.tflite"
        private const val FP32_BYTE_SIZE = 5_095_040L
        private const val FP32_SHA256 = "3f4737864a943fd34bf91e6ea0b68594e989a79578f048a5ecbfa049fe73e854"

        private val TEST_OFFICIAL_SPEC = PinnedReleaseModelSpec(
            modelId = "pool539-200k-fp16",
            contractId = CausalBand5ModelContract.CONTRACT_ID,
            releaseTag = "v1.0.0",
            assetFileName = "pool539-200k-fp16.tflite",
            primaryUrl = "https://github.com/WluhWluh/causal-bs-tfc-tdf/releases/download/v1.0.0/pool539-200k-fp16.tflite",
            expectedByteSize = 2_608_148L,
            expectedSha256 = "8ee06e8d67d803c30f4068b4267abfc7517fee0b1ece410e10da95f8b247ecd2",
        )
    }
}
