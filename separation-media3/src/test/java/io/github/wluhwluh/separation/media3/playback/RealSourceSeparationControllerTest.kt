package io.github.wluhwluh.separation.media3.playback

import android.net.Uri
import androidx.media3.common.AudioAttributes
import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.common.MimeTypes
import androidx.media3.common.PlaybackParameters
import androidx.media3.exoplayer.audio.AudioOffloadSupport
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.source.MediaSource
import io.github.wluhwluh.separation.core.model.CausalBand5ModelContract
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.SourceSeparationInferenceSession
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.model.SeparationExternalBlockReason
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SourceSeparationState
import io.github.wluhwluh.separation.media3.preferences.SourceSeparationPreferencesStore
import java.io.File
import java.lang.reflect.Proxy
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class RealSourceSeparationControllerTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun `initial hydration restores savedBlend without clobbering early user commitBlend`() = runBlocking {
        val modelFile = tempFolder.newFile("ctrl-hydrate.tflite").apply { writeBytes(ByteArray(16)) }
        val readGate = CompletableDeferred<Unit>()
        val prefs = FakePreferencesStore(initialSavedBlend = 0.25f, readGate = readGate)
        val repo = FakeControllerModelRepository(modelFile)
        val coordinator = newCoordinator(repo)

        val controller = RealSourceSeparationController(
            coordinator = coordinator,
            modelRepository = repo,
            preferencesStore = prefs,
            ioDispatcher = Dispatchers.Default
        )

        // Commit a valid blend [0f..1f] before initial DataStore read completes!
        controller.commitBlend(0.9f)
        waitForState(controller) { it.liveBlend == 0.9f && it.savedBlend == 0.9f }

        // Out-of-range inputs also sanitize cleanly to 1.0f without clobbering.
        controller.commitBlend(1.75f)
        waitForState(controller) { it.liveBlend == 1.0f && it.savedBlend == 1.0f }

        // Unblock initial DataStore read returning 0.25f; early user commit must still win.
        readGate.complete(Unit)
        waitForState(controller) { !it.isHydrating }

        assertEquals(1.0f, controller.state.value.savedBlend, 1e-6f)
        assertEquals(1.0f, prefs.savedBlend, 1e-6f)

        controller.close()
        coordinator.release()
    }

    @Test
    fun `setEnabled respects missing model and bit perfect conflicts`() = runBlocking {
        val modelFile = tempFolder.newFile("ctrl-enable.tflite").apply { writeBytes(ByteArray(16)) }
        val prefs = FakePreferencesStore(initialSavedBlend = 0.5f)
        val repo = FakeControllerModelRepository(modelFile, initialState = LocalModelState.Missing)
        val coordinator = newCoordinator(repo)

        val controller = RealSourceSeparationController(
            coordinator = coordinator,
            modelRepository = repo,
            preferencesStore = prefs,
            ioDispatcher = Dispatchers.Default
        )
        waitForState(controller) { !it.isHydrating }

        // Cannot enable when model is missing.
        controller.setEnabled(true)
        assertFalse(controller.state.value.enabled)

        // Once model becomes ready, refreshModelState + setEnabled succeeds unless bit-perfect is active.
        repo.setReady(modelFile)
        controller.refreshModelState()
        waitForState(controller) { it.isModelReady }
        controller.setEnabled(true)
        waitForState(controller) { it.enabled }

        coordinator.setExternalBlock(SeparationExternalBlockReason.BIT_PERFECT, active = true)
        waitForState(controller) { !it.enabled && it.isExternallyBlocked }
        assertEquals(setOf(SeparationExternalBlockReason.BIT_PERFECT), controller.state.value.externalBlockReasons)
        controller.setEnabled(true)
        assertFalse(controller.state.value.enabled)

        controller.close()
        coordinator.release()
    }

    @Test
    fun `previewBlend updates live without persisting while commitBlend and resetBlend persist`() = runBlocking {
        val modelFile = tempFolder.newFile("ctrl-blend.tflite").apply { writeBytes(ByteArray(16)) }
        val prefs = FakePreferencesStore(initialSavedBlend = 0.8f)
        val repo = FakeControllerModelRepository(modelFile)
        val coordinator = newCoordinator(repo)

        val controller = RealSourceSeparationController(
            coordinator = coordinator,
            modelRepository = repo,
            preferencesStore = prefs,
            ioDispatcher = Dispatchers.Default
        )
        waitForState(controller) { !it.isHydrating && it.savedBlend == 0.8f }

        controller.previewBlend(0.3f)
        waitForState(controller) { it.liveBlend == 0.3f }
        assertEquals(0.8f, prefs.savedBlend, 1e-6f) // not persisted yet

        controller.commitBlend(0.95f)
        waitForState(controller) { it.liveBlend == 0.95f && it.savedBlend == 0.95f }
        waitForCondition { prefs.savedBlend == 0.95f }

        controller.resetBlend()
        waitForState(controller) { it.savedBlend == SourceSeparationMixCurve.DEFAULT_BLEND }
        waitForCondition { prefs.savedBlend == SourceSeparationMixCurve.DEFAULT_BLEND }

        controller.close()
        coordinator.release()
    }

    @Test
    fun `deleting or replacing model immediately force-disables active separation`() = runBlocking {
        val modelFile = tempFolder.newFile("ctrl-delete.tflite").apply { writeBytes(ByteArray(16)) }
        val prefs = FakePreferencesStore(initialSavedBlend = 0.5f)
        val repo = FakeControllerModelRepository(modelFile)
        val coordinator = newCoordinator(repo)

        val controller = RealSourceSeparationController(
            coordinator = coordinator,
            modelRepository = repo,
            preferencesStore = prefs,
            ioDispatcher = Dispatchers.Default
        )
        waitForState(controller) { !it.isHydrating && it.isModelReady }

        controller.setEnabled(true)
        waitForState(controller) { it.enabled }

        controller.deleteModel()
        waitForState(controller) { !it.enabled && !it.isModelReady }
        assertEquals(SeparationSessionPhase.IDLE, controller.state.value.sessionPhase)
        assertEquals(1, repo.deleteCalls)
        assertEquals(1, repo.cancelCalls)

        // Attach a configured AudioSink so sessionPhase leaves IDLE upon setEnabled(true), then verify
        // successful model replacement force-disables the active session before loading the new file.
        val proxyDelegate = Proxy.newProxyInstance(
            AudioSink::class.java.classLoader,
            arrayOf(AudioSink::class.java)
        ) { _, method, _ ->
            when (method.name) {
                "supportsFormat" -> true
                "getFormatSupport" -> AudioSink.SINK_FORMAT_SUPPORTED_DIRECTLY
                "getFormatOffloadSupport" -> AudioOffloadSupport.DEFAULT_UNSUPPORTED
                "getCurrentPositionUs" -> 0L
                "handleBuffer" -> true
                "isEnded" -> false
                "hasPendingData" -> false
                "getAudioTrackBufferSizeUs" -> 500_000L
                "getPlaybackParameters" -> PlaybackParameters.DEFAULT
                "getSkipSilenceEnabled" -> false
                "getAudioAttributes" -> AudioAttributes.DEFAULT
                else -> null
            }
        } as AudioSink
        val binding = coordinator.createBinding(isPrimary = true)
        val sink = binding.wrapAudioSink(proxyDelegate)
        val pcmFormat = Format.Builder()
            .setSampleMimeType(MimeTypes.AUDIO_RAW)
            .setPcmEncoding(C.ENCODING_PCM_16BIT)
            .setChannelCount(2)
            .setSampleRate(44_100)
            .build()
        sink.configure(
            AudioSink.AudioSinkConfig.Builder(pcmFormat)
                .setMediaPeriodId(MediaSource.MediaPeriodId("swap-test"))
                .build()
        )

        sink.play()

        repo.setReady(modelFile)
        controller.refreshModelState()
        waitForState(controller) { it.isModelReady }
        controller.setEnabled(true)

        val dummyPcm = ByteBuffer.allocateDirect(2048 * 4).order(ByteOrder.LITTLE_ENDIAN)
        val deadlinePump = System.currentTimeMillis() + 3_000L
        while (controller.state.value.sessionPhase == SeparationSessionPhase.IDLE &&
            System.currentTimeMillis() < deadlinePump
        ) {
            dummyPcm.rewind()
            sink.handleBuffer(dummyPcm, 0L, 1)
            delay(5)
        }
        waitForState(controller) { it.enabled && it.sessionPhase != SeparationSessionPhase.IDLE }

        controller.downloadOfficialModel()
        waitForCondition { repo.officialDownloadCalls == 1 }
        waitForState(controller) { !it.enabled }

        controller.cancelModelTransfer()
        assertEquals(2, repo.cancelCalls)

        controller.close()
        coordinator.release()
    }

    private suspend fun waitForState(
        controller: SourceSeparationController,
        timeoutMs: Long = 3_000L,
        predicate: (SourceSeparationState) -> Boolean
    ) {
        waitForCondition(timeoutMs) { predicate(controller.state.value) }
    }

    private suspend fun waitForCondition(timeoutMs: Long = 3_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            if (System.currentTimeMillis() > deadline) {
                error("Timed out after ${timeoutMs}ms waiting for controller condition")
            }
            delay(10)
        }
    }

    private fun newCoordinator(repo: SourceSeparationModelRepository): PlaybackSeparationCoordinator =
        PlaybackSeparationCoordinator(
            runtimeProvider = FakeCoordRuntimeProvider(),
            modelRepository = repo,
            passthroughProbe = object : PassthroughFallbackProbe {
                override fun hasLocalPcmDecoder(sampleMimeType: String?): Boolean = true
            },
            graceTimerSchedulerFactory = {
                object : GraceTimerScheduler {
                    override fun schedule(delayMs: Long, action: () -> Unit) = GraceTimerHandle {}
                }
            },
            audioDeviceRouteMonitorFactory = { null },
            numCpuThreads = 1,
            autoMonitorAudioRouteChanges = false,
            clockMs = AtomicLong(1_000L)::get,
            nanoTimeProvider = System::nanoTime,
            threadPrioritySetter = {},
            graceReleaseDelayMs = SeparationWorkerPool.DEFAULT_GRACE_RELEASE_DELAY_MS,
            prefillMaxMs = SourceSeparationAudioSink.DEFAULT_PREFILL_MAX_MS,
            absorbLeadWaitMaxMs = SourceSeparationAudioSink.DEFAULT_ABSORB_LEAD_WAIT_MAX_MS,
            eosHardTimeoutMs = SourceSeparationAudioSink.DEFAULT_EOS_HARD_TIMEOUT_MS,
            pausedRefillTargetUs = SourceSeparationAudioSink.DEFAULT_PAUSED_REFILL_TARGET_US
        )

    private class FakePreferencesStore(
        initialSavedBlend: Float,
        private val readGate: CompletableDeferred<Unit>? = null
    ) : SourceSeparationPreferencesStore {
        @Volatile var savedBlend: Float = initialSavedBlend

        override suspend fun readSavedBlend(): Float {
            readGate?.await()
            return savedBlend
        }

        override suspend fun writeSavedBlend(blend: Float) {
            savedBlend = blend
        }
    }

    private class FakeCoordRuntimeProvider : SourceSeparationRuntimeProvider {
        override suspend fun createSession(
            modelFile: File,
            numThreads: Int?
        ): Result<SourceSeparationInferenceSession> = Result.success(
            object : SourceSeparationInferenceSession {
                override val actualCpuThreads: Int = numThreads ?: 1
                override fun configurePairCount(pairCount: Int) {}
                override fun ensurePairCapacity(minPairCount: Int) {}
                override fun runPair(pairIndex: Int, packedInput: FloatArray, envInput: FloatArray, vocalOutput: FloatArray) {}
                override fun resetPairCache(pairIndex: Int) {}
                override fun resetCaches() {}
                override fun close() {}
            }
        )
    }

    private class FakeControllerModelRepository(
        private val modelFile: File,
        initialState: LocalModelState? = null
    ) : SourceSeparationModelRepository {
        override val pinnedSpec = PinnedReleaseModelSpec(
            modelId = "test-model",
            contractId = CausalBand5ModelContract.CONTRACT_ID,
            releaseTag = "v1.0.0",
            assetFileName = "test.tflite",
            primaryUrl = "https://example.com/test.tflite",
            expectedByteSize = 16L,
            expectedSha256 = "0".repeat(64)
        )
        private val _transferState = MutableStateFlow<ModelTransferState>(ModelTransferState.Idle)
        override val transferState: StateFlow<ModelTransferState> = _transferState

        @Volatile
        private var currentLocal: LocalModelState = initialState ?: readyState(modelFile)

        @Volatile var deleteCalls = 0
        @Volatile var officialDownloadCalls = 0
        @Volatile var cancelCalls = 0

        fun setReady(file: File) {
            currentLocal = readyState(file)
        }

        private fun readyState(file: File) = LocalModelState.Present(
            file = file,
            byteSize = 16L,
            sha256 = "0".repeat(64),
            hashMatchStatus = HashMatchStatus.MATCHES_PINNED
        )

        override suspend fun inspectLocalModel(): LocalModelState = currentLocal

        override suspend fun downloadOfficialModel(): Result<LocalModelState.Present> {
            officialDownloadCalls++
            val next = readyState(modelFile)
            currentLocal = next
            return Result.success(next)
        }

        override suspend fun downloadModelFromUrl(url: String): Result<LocalModelState.Present> {
            val next = readyState(modelFile)
            currentLocal = next
            return Result.success(next)
        }

        override suspend fun importLocalModel(uri: Uri): Result<LocalModelState.Present> {
            val next = readyState(modelFile)
            currentLocal = next
            return Result.success(next)
        }

        override fun cancelTransfer() {
            cancelCalls++
        }

        override suspend fun deleteLocalModel() {
            deleteCalls++
            currentLocal = LocalModelState.Missing
        }
    }
}
