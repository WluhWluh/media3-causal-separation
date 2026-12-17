package io.github.wluhwluh.separation.media3.playback

import androidx.annotation.OptIn
import androidx.media3.common.AudioAttributes
import androidx.media3.common.AuxEffectInfo
import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.common.MimeTypes
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioOffloadSupport
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.source.MediaSource
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.SourceSeparationInferenceSession
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.model.SeparationExternalBlockReason
import io.github.wluhwluh.separation.media3.model.SeparationPlaybackEvent
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SeparationUnsupportedReason
import io.github.wluhwluh.separation.media3.model.UnsupportedNoticeTrigger
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.lang.reflect.Proxy
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

@OptIn(UnstableApi::class)
class MultiDeckPlaybackCoordinatorTest {

    private class FakeModelRepo : SourceSeparationModelRepository {
        private val file = File.createTempFile("multi-deck-model", ".tflite").apply { deleteOnExit() }
        override val pinnedSpec: PinnedReleaseModelSpec? = null
        override val transferState: StateFlow<ModelTransferState> = MutableStateFlow(ModelTransferState.Idle)
        override suspend fun inspectLocalModel(): LocalModelState = LocalModelState.Present(
            file = file,
            byteSize = 2048L,
            sha256 = "0".repeat(64),
            hashMatchStatus = HashMatchStatus.NO_PINNED_SPEC,
        )
        override suspend fun downloadOfficialModel(): Result<LocalModelState.Present> = Result.failure(UnsupportedOperationException())
        override suspend fun downloadModelFromUrl(url: String): Result<LocalModelState.Present> = Result.failure(UnsupportedOperationException())
        override suspend fun importLocalModel(uri: android.net.Uri): Result<LocalModelState.Present> = Result.failure(UnsupportedOperationException())
        override fun cancelTransfer() = Unit
        override suspend fun deleteLocalModel() = Unit
    }

    private class ControlledSession(
        private val nanoClock: AtomicLong? = null,
        private val perSlotBlockNs: (slotIndex: Int) -> Long = { 5_000_000L },
    ) : SourceSeparationInferenceSession {
        override val actualCpuThreads: Int = 4
        val configureCalls = AtomicInteger(0)
        val ensureCapacityHistory = CopyOnWriteArrayList<Int>()
        val runCalls = AtomicInteger(0)

        override fun configurePairCount(pairCount: Int) {
            configureCalls.incrementAndGet()
        }

        override fun ensurePairCapacity(minPairCount: Int) {
            ensureCapacityHistory.add(minPairCount)
        }

        override fun runPair(
            pairIndex: Int,
            packedInput: FloatArray,
            envInput: FloatArray,
            vocalOutput: FloatArray,
        ) {
            runCalls.incrementAndGet()
            nanoClock?.addAndGet(perSlotBlockNs(pairIndex))
            vocalOutput.fill(0f)
        }

        override fun resetPairCache(pairIndex: Int) = Unit
        override fun resetCaches() = Unit
        override fun close() = Unit
    }

    private class FakeRuntime(private val factory: () -> SourceSeparationInferenceSession) :
        SourceSeparationRuntimeProvider {
        val createCount = AtomicInteger(0)

        override suspend fun createSession(
            modelFile: File,
            numThreads: Int?,
        ): Result<SourceSeparationInferenceSession> {
            createCount.incrementAndGet()
            return Result.success(factory())
        }
    }

    private class FakeGraceScheduler : GraceTimerScheduler {
        private val tasks = mutableListOf<() -> Unit>()
        override fun schedule(delayMs: Long, action: () -> Unit): GraceTimerHandle {
            tasks.add(action)
            return GraceTimerHandle { tasks.remove(action) }
        }

        fun fireAll() {
            val snapshot = tasks.toList()
            tasks.clear()
            snapshot.forEach { it() }
        }
    }

    private class FakeInnerSink : AudioSink {
        var flushCount = 0
        var writtenBytes = 0
        var currentPositionUs: Long = 0L
        var lastWrittenBytesCopy: ByteArray = ByteArray(0)

        override fun setListener(listener: AudioSink.Listener) = Unit
        override fun supportsFormat(format: Format): Boolean = true
        override fun getFormatSupport(format: Format): Int = AudioSink.SINK_FORMAT_SUPPORTED_DIRECTLY
        override fun getFormatOffloadSupport(format: Format): AudioOffloadSupport = AudioOffloadSupport.DEFAULT_UNSUPPORTED
        override fun getCurrentPositionUs(sourceEnded: Boolean): Long = currentPositionUs
        override fun configure(audioSinkConfig: AudioSink.AudioSinkConfig) = Unit
        override fun play() = Unit
        override fun handleDiscontinuity() = Unit
        override fun handleBuffer(buffer: ByteBuffer, presentationTimeUs: Long, encodedAccessUnitCount: Int): Boolean {
            val rem = buffer.remaining()
            if (rem > 0) {
                val copy = ByteArray(rem)
                buffer.get(copy)
                lastWrittenBytesCopy = copy
                writtenBytes += rem
            }
            return true
        }

        override fun playToEndOfStream() = Unit
        override fun isEnded(): Boolean = false
        override fun hasPendingData(): Boolean = false
        override fun setPlaybackParameters(playbackParameters: PlaybackParameters) = Unit
        override fun getPlaybackParameters(): PlaybackParameters = PlaybackParameters.DEFAULT
        override fun setSkipSilenceEnabled(skipSilenceEnabled: Boolean) = Unit
        override fun getSkipSilenceEnabled(): Boolean = false
        override fun setAudioAttributes(audioAttributes: AudioAttributes) = Unit
        override fun getAudioAttributes(): AudioAttributes? = null
        override fun setAudioSessionId(audioSessionId: Int) = Unit
        override fun setAuxEffectInfo(auxEffectInfo: AuxEffectInfo) = Unit
        override fun setPreferredDevice(audioDeviceInfo: android.media.AudioDeviceInfo?) = Unit
        override fun enableTunnelingV21() = Unit
        override fun disableTunneling() = Unit
        override fun setVolume(volume: Float) = Unit
        override fun pause() = Unit
        override fun flush() {
            flushCount++
        }

        override fun reset() = Unit
        override fun release() = Unit
        override fun getAudioTrackBufferSizeUs(): Long = 250_000L
    }

    private fun pcmConfig(periodUid: String, sampleRateHz: Int = 44_100, channels: Int = 2): AudioSink.AudioSinkConfig {
        val format = Format.Builder()
            .setSampleMimeType(MimeTypes.AUDIO_RAW)
            .setSampleRate(sampleRateHz)
            .setChannelCount(channels)
            .setPcmEncoding(C.ENCODING_PCM_16BIT)
            .build()
        return AudioSink.AudioSinkConfig.Builder(format)
            .setMediaPeriodId(MediaSource.MediaPeriodId(periodUid))
            .build()
    }

    private fun makePcm16Buffer(frames: Int, channels: Int = 2): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(frames * channels * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until frames * channels) {
            buf.putShort(((i % 64) * 200).toShort())
        }
        buf.flip()
        return buf
    }

    private fun createCoordinator(
        runtime: SourceSeparationRuntimeProvider,
        graceScheduler: FakeGraceScheduler = FakeGraceScheduler(),
        clockMs: AtomicLong = AtomicLong(1_000L),
        nanoClock: AtomicLong = AtomicLong(0L),
        postOverlapOverloadGraceMs: Long = PlaybackSeparationCoordinator.DEFAULT_POST_OVERLAP_OVERLOAD_GRACE_MS,
    ): PlaybackSeparationCoordinator = PlaybackSeparationCoordinator(
        runtimeProvider = runtime,
        modelRepository = FakeModelRepo(),
        passthroughProbe = DefaultPassthroughFallbackProbe(ffmpegSupports = { false }, mediaCodecHasPcmDecoder = { false }),
        graceTimerSchedulerFactory = { graceScheduler },
        audioDeviceRouteMonitorFactory = { null },
        numCpuThreads = null,
        autoMonitorAudioRouteChanges = false,
        clockMs = clockMs::get,
        nanoTimeProvider = nanoClock::get,
        threadPrioritySetter = {},
        graceReleaseDelayMs = SeparationWorkerPool.DEFAULT_GRACE_RELEASE_DELAY_MS,
        prefillMaxMs = SourceSeparationAudioSink.DEFAULT_PREFILL_MAX_MS,
        absorbLeadWaitMaxMs = SourceSeparationAudioSink.DEFAULT_ABSORB_LEAD_WAIT_MAX_MS,
        eosHardTimeoutMs = SourceSeparationAudioSink.DEFAULT_EOS_HARD_TIMEOUT_MS,
        pausedRefillTargetUs = SourceSeparationAudioSink.DEFAULT_PAUSED_REFILL_TARGET_US,
        postOverlapOverloadGraceMs = postOverlapOverloadGraceMs,
    )

    private fun pumpSinkUntilWet(
        sink: AudioSink,
        startPtsUs: Long = 0L,
        checkWet: () -> Boolean,
    ): Long {
        var pts = startPtsUs
        for (i in 0 until 40) {
            if (checkWet()) return pts
            sink.handleBuffer(makePcm16Buffer(4_096), pts, 1)
            pts += 92_880L
            Thread.sleep(15)
        }
        return pts
    }

    private fun fakePlayer(pausedSeekable: Boolean = true): Player = Proxy.newProxyInstance(
        Player::class.java.classLoader,
        arrayOf(Player::class.java),
    ) { _, method, _ ->
        when (method.name) {
            "getPlaybackState" -> Player.STATE_READY
            "getPlayWhenReady" -> !pausedSeekable
            "isCurrentMediaItemSeekable" -> pausedSeekable
            else -> null
        }
    } as Player

    @Test
    fun dualDeckCrossfadeSharesSingleNativeSessionSwapsPrimaryAndRebuildsStandbyCleanly() {
        val session = ControlledSession()
        val runtime = FakeRuntime { session }
        val coordinator = createCoordinator(runtime)
        try {
            val deckA = coordinator.createBinding(isPrimary = true)
            val deckB = coordinator.createBinding(isPrimary = false)
            val innerA = FakeInnerSink()
            val innerB = FakeInnerSink()
            val sinkA = deckA.wrapAudioSink(innerA)
            val sinkB = deckB.wrapAudioSink(innerB)
            deckA.attachPlayer(fakePlayer(pausedSeekable = false))
            deckB.attachPlayer(fakePlayer(pausedSeekable = false))

            // Start Deck A in wet separation.
            sinkA.configure(pcmConfig("track-A"))
            sinkA.play()
            coordinator.setEnabled(true)
            pumpSinkUntilWet(sinkA) { coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET }
            assertEquals(SeparationSessionPhase.RUNNING_WET, coordinator.snapshot.value.sessionPhase)
            assertEquals(1, runtime.createCount.get())
            assertEquals(0, session.configureCalls.get())
            assertEquals(listOf(1), session.ensureCapacityHistory)

            // Deck B pre-buffers and enters wet separation concurrently: grows lazily 1 -> 2 with zero reconfigure.
            sinkB.configure(pcmConfig("track-B"))
            sinkB.play()
            val beforeB = innerB.writtenBytes
            pumpSinkUntilWet(sinkB) { innerB.writtenBytes > beforeB + 16_384 }
            assertEquals("Second deck must share the single native session", 1, runtime.createCount.get())
            assertEquals("Second deck must never call destructive configurePairCount", 0, session.configureCalls.get())
            assertEquals("Pool must grow non-destructively from 1 to 2 slots", listOf(1, 2), session.ensureCapacityHistory)

            // Swap roles during crossfade: Deck B becomes primary with zero flicker to IDLE/LOADING.
            deckB.markAsPrimary()
            assertEquals(SeparationSessionPhase.RUNNING_WET, coordinator.snapshot.value.sessionPhase)
            assertTrue(coordinator.snapshot.value.isPlaying)
            assertTrue(coordinator.isAudioOffloadBlocked.value)

            // Outgoing Deck A stops and resets (returns its slots), while Deck B keeps playing wet.
            sinkA.pause()
            sinkA.reset()
            assertEquals(SeparationSessionPhase.RUNNING_WET, coordinator.snapshot.value.sessionPhase)
            assertTrue(coordinator.isAudioOffloadBlocked.value)

            // Rebuild standby Deck A (close + createBinding): Deck B remains uninterrupted and freed slot is reused.
            deckA.close()
            assertEquals(1, coordinator.activeBindingCount())
            assertEquals(SeparationSessionPhase.RUNNING_WET, coordinator.snapshot.value.sessionPhase)

            val deckA2 = coordinator.createBinding(isPrimary = false)
            val innerA2 = FakeInnerSink()
            val sinkA2 = deckA2.wrapAudioSink(innerA2)
            sinkA2.configure(pcmConfig("track-C"))
            sinkA2.play()
            pumpSinkUntilWet(sinkA2) { innerA2.writtenBytes > 16_384 }
            assertEquals(1, runtime.createCount.get())
            assertEquals(0, session.configureCalls.get())
            assertEquals(listOf(1, 2), session.ensureCapacityHistory)

            // Paused in-memory remix remains intact on primary Deck B.
            sinkB.pause()
            innerB.currentPositionUs = 20_000L
            val flushesBefore = innerB.flushCount
            coordinator.commitBlend(1.0f)
            assertEquals(flushesBefore, innerB.flushCount)
            sinkB.play()
            assertEquals("Paused commitBlend must remix primary Deck B in memory on play()", flushesBefore + 1, innerB.flushCount)
        } finally {
            coordinator.release()
        }
    }

    @Test
    fun secondaryUnsupportedTrackSuppressesToastUntilPromotedToPrimary() = runBlocking {
        val runtime = FakeRuntime { ControlledSession() }
        val coordinator = createCoordinator(runtime)
        val events = CopyOnWriteArrayList<SeparationPlaybackEvent>()
        val collectJob = launch(Dispatchers.Unconfined) {
            coordinator.playbackEvents.collect { events.add(it) }
        }
        try {
            val deckA = coordinator.createBinding(isPrimary = true)
            val deckB = coordinator.createBinding(isPrimary = false)
            val sinkA = deckA.wrapAudioSink(FakeInnerSink())
            val sinkB = deckB.wrapAudioSink(FakeInnerSink())

            sinkA.configure(pcmConfig("supported-A", sampleRateHz = 44_100))
            sinkA.play()
            coordinator.setEnabled(true)
            pumpSinkUntilWet(sinkA) { coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET }

            // Secondary Deck B pre-buffers an unsupported 384 kHz track: must NOT emit user toast yet!
            sinkB.configure(pcmConfig("unsupported-B", sampleRateHz = 384_000))
            assertTrue("Secondary unsupported track must not interrupt primary with a toast", events.isEmpty())
            assertEquals(SeparationSessionPhase.RUNNING_WET, coordinator.snapshot.value.sessionPhase)

            // Once crossfade promotes Deck B to primary, snapshot flips and toast emits exactly once.
            deckB.markAsPrimary()
            assertEquals(SeparationSessionPhase.BYPASS_UNSUPPORTED, coordinator.snapshot.value.sessionPhase)
            assertEquals(
                SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED,
                coordinator.snapshot.value.unsupportedReason,
            )
            assertEquals(1, events.size)
            val evt = events.single() as SeparationPlaybackEvent.UnsupportedTrackBypassed
            assertEquals(UnsupportedNoticeTrigger.TRACK_CHANGED_TO_UNSUPPORTED, evt.trigger)
        } finally {
            collectJob.cancel()
            coordinator.release()
        }
    }

    @Test
    fun secondaryOverloadDegradesOnlySecondaryDuringOverlapAndRearmsAfterReset() = runBlocking {
        val nanoClock = AtomicLong(0L)
        // Slot 0 (primary Deck A) is fast (5 ms/block); slot 1 (secondary Deck B) is slow (200 ms/block > 92.88 ms).
        val session = ControlledSession(
            nanoClock = nanoClock,
            perSlotBlockNs = { slot -> if (slot == 0) 5_000_000L else 200_000_000L },
        )
        val runtime = FakeRuntime { session }
        val coordinator = createCoordinator(runtime = runtime, nanoClock = nanoClock)
        val events = CopyOnWriteArrayList<SeparationPlaybackEvent>()
        val collectJob = launch(Dispatchers.Unconfined) {
            coordinator.playbackEvents.collect { events.add(it) }
        }
        try {
            val deckA = coordinator.createBinding(isPrimary = true)
            val deckB = coordinator.createBinding(isPrimary = false)
            val sinkA = deckA.wrapAudioSink(FakeInnerSink())
            val sinkB = deckB.wrapAudioSink(FakeInnerSink())

            sinkA.configure(pcmConfig("primary-A"))
            sinkA.play()
            coordinator.setEnabled(true)
            pumpSinkUntilWet(sinkA) { coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET }

            // Feed enough blocks into slow secondary Deck B (warmup=6 + K=5 = 11 blocks) to trigger overload.
            sinkB.configure(pcmConfig("secondary-B"))
            sinkB.play()
            var ptsB = 0L
            repeat(18) {
                sinkB.handleBuffer(makePcm16Buffer(4_096), ptsB, 1)
                ptsB += 92_880L
                Thread.sleep(15)
            }

            // Primary Deck A MUST stay enabled and RUNNING_WET with NO global OverloadAutoDisabled event!
            assertTrue("Primary deck must remain enabled when only secondary overloads", coordinator.snapshot.value.userEnabled)
            assertEquals(SeparationSessionPhase.RUNNING_WET, coordinator.snapshot.value.sessionPhase)
            assertTrue("Secondary overlap degradation must not emit global overload disable", events.isEmpty())

            // Resetting secondary Deck B after crossfade re-arms it cleanly for future tracks.
            sinkB.pause()
            sinkB.reset()
            assertTrue(coordinator.snapshot.value.userEnabled)
        } finally {
            collectJob.cancel()
            coordinator.release()
        }
    }

    @Test
    fun generalizedExternalRouteBlocksDisableAllDecksAndTrackIndependentReasons() = runBlocking {
        val runtime = FakeRuntime { ControlledSession() }
        val coordinator = createCoordinator(runtime)
        val events = CopyOnWriteArrayList<SeparationPlaybackEvent>()
        val collectJob = launch(Dispatchers.Unconfined) {
            coordinator.playbackEvents.collect { events.add(it) }
        }
        try {
            val deckA = coordinator.createBinding(isPrimary = true)
            val deckB = coordinator.createBinding(isPrimary = false)
            val sinkA = deckA.wrapAudioSink(FakeInnerSink())
            val sinkB = deckB.wrapAudioSink(FakeInnerSink())

            sinkA.configure(pcmConfig("A"))
            sinkB.configure(pcmConfig("B"))
            sinkA.play()
            coordinator.setEnabled(true)
            pumpSinkUntilWet(sinkA) { coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET }

            // Remote Cast block disables separation across all decks and emits ExternalRouteBlocked(REMOTE_OUTPUT).
            coordinator.setExternalBlock(SeparationExternalBlockReason.REMOTE_OUTPUT, true)
            assertFalse(coordinator.snapshot.value.userEnabled)
            assertTrue(coordinator.snapshot.value.isExternallyBlocked)
            assertEquals(setOf(SeparationExternalBlockReason.REMOTE_OUTPUT), coordinator.snapshot.value.externalBlockReasons)
            assertEquals(
                SeparationPlaybackEvent.ExternalRouteBlocked(SeparationExternalBlockReason.REMOTE_OUTPUT),
                events.last(),
            )

            // Adding BIT_PERFECT while REMOTE_OUTPUT is active keeps both reasons tracked.
            coordinator.setExternalBlock(SeparationExternalBlockReason.BIT_PERFECT, true)
            assertTrue(coordinator.snapshot.value.isExternallyBlocked)
            assertEquals(
                setOf(SeparationExternalBlockReason.REMOTE_OUTPUT, SeparationExternalBlockReason.BIT_PERFECT),
                coordinator.snapshot.value.externalBlockReasons,
            )

            // Attempting setEnabled(true) while blocked emits ExternalRouteBlocked for the first active reason.
            coordinator.setEnabled(true)
            assertFalse(coordinator.snapshot.value.userEnabled)
            assertEquals(
                SeparationPlaybackEvent.ExternalRouteBlocked(SeparationExternalBlockReason.REMOTE_OUTPUT),
                events.last(),
            )

            // Clearing REMOTE_OUTPUT leaves BIT_PERFECT blocking and emits ExternalRouteBlocked(BIT_PERFECT).
            coordinator.setExternalBlock(SeparationExternalBlockReason.REMOTE_OUTPUT, false)
            assertTrue(coordinator.snapshot.value.isExternallyBlocked)
            coordinator.setEnabled(true)
            assertFalse(coordinator.snapshot.value.userEnabled)
            assertEquals(
                SeparationPlaybackEvent.ExternalRouteBlocked(SeparationExternalBlockReason.BIT_PERFECT),
                events.last(),
            )

            // Clearing BIT_PERFECT restores normal enablement.
            coordinator.setExternalBlock(SeparationExternalBlockReason.BIT_PERFECT, false)
            assertFalse(coordinator.snapshot.value.isExternallyBlocked)
            assertTrue(coordinator.snapshot.value.externalBlockReasons.isEmpty())
            coordinator.setEnabled(true)
            assertTrue(coordinator.snapshot.value.userEnabled)
        } finally {
            collectJob.cancel()
            coordinator.release()
        }
    }

    @Test
    fun disablingWithIdleStandbyDeckReleasesCoordinatorOffloadLockAfterPrimaryGraceExpires() {
        val runtime = FakeRuntime { ControlledSession() }
        val graceScheduler = FakeGraceScheduler()
        val coordinator = createCoordinator(runtime, graceScheduler = graceScheduler)
        try {
            val deckA = coordinator.createBinding(isPrimary = true)
            val deckB = coordinator.createBinding(isPrimary = false)
            val sinkA = deckA.wrapAudioSink(FakeInnerSink())
            // Leave sinkB completely unconfigured / idle in BYPASS, matching an unused crossfade deck.
            deckB.wrapAudioSink(FakeInnerSink())

            sinkA.configure(pcmConfig("A"))
            sinkA.play()
            coordinator.setEnabled(true)
            val nextPts = pumpSinkUntilWet(sinkA) {
                coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            assertTrue(coordinator.isAudioOffloadBlocked.value)

            // Disable separation: idle sinkB must clear its offload lock immediately while active
            // sinkA keeps the coordinator holding offload during its 15 s grace window.
            coordinator.setEnabled(false)
            assertFalse(coordinator.snapshot.value.userEnabled)
            assertTrue(sinkA.handleBuffer(makePcm16Buffer(4_096), nextPts, 1))
            assertEquals(SeparationSessionPhase.GRACE_UNITY, coordinator.snapshot.value.sessionPhase)
            assertTrue(coordinator.isAudioOffloadBlocked.value)

            // Once sinkA's grace expires (even while sinkB never receives a single callback),
            // coordinator.isAudioOffloadBlocked must flip back to false.
            graceScheduler.fireAll()
            sinkA.handleBuffer(makePcm16Buffer(4_096), nextPts + 92_879L, 1)
            assertEquals(SeparationSessionPhase.IDLE, coordinator.snapshot.value.sessionPhase)
            assertFalse(
                "Idle standby Deck B must not pin coordinator isAudioOffloadBlocked=true after grace expires",
                coordinator.isAudioOffloadBlocked.value,
            )
            assertFalse(coordinator.snapshot.value.isAudioOffloadBlocked)

            // Also verify enabling and disabling while both decks are completely idle releases immediately.
            sinkA.reset()
            coordinator.setEnabled(true)
            assertTrue(coordinator.isAudioOffloadBlocked.value)
            coordinator.setEnabled(false)
            assertFalse(coordinator.isAudioOffloadBlocked.value)
        } finally {
            coordinator.release()
        }
    }

    @Test
    fun primaryOverloadSuppressedDuringOverlapAndPostOverlapGraceThenResumes() = runBlocking {
        val clockMs = AtomicLong(1_000L)
        val nanoClock = AtomicLong(0L)
        val slowPrimary = AtomicBoolean(false)
        val session = ControlledSession(
            nanoClock = nanoClock,
            perSlotBlockNs = { slot -> if (slot == 0 && !slowPrimary.get()) 5_000_000L else 200_000_000L },
        )
        val runtime = FakeRuntime { session }
        val coordinator = createCoordinator(
            runtime = runtime,
            clockMs = clockMs,
            nanoClock = nanoClock,
            postOverlapOverloadGraceMs = 4_000L,
        )
        val events = CopyOnWriteArrayList<SeparationPlaybackEvent>()
        val collectJob = launch(Dispatchers.Unconfined) {
            coordinator.playbackEvents.collect { events.add(it) }
        }
        try {
            val deckA = coordinator.createBinding(isPrimary = true)
            val deckB = coordinator.createBinding(isPrimary = false)
            val sinkA = deckA.wrapAudioSink(FakeInnerSink()) as SourceSeparationAudioSink
            val sinkB = deckB.wrapAudioSink(FakeInnerSink()) as SourceSeparationAudioSink

            sinkA.configure(pcmConfig("primary-A"))
            sinkA.play()
            coordinator.setEnabled(true)
            var ptsA = pumpSinkUntilWet(sinkA) {
                coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            assertFalse(coordinator.isOverloadAutoDisableSuppressed())

            // Start overlapping playback on secondary Deck B (simulating a crossfade).
            sinkB.configure(pcmConfig("secondary-B"))
            sinkB.play()
            assertTrue(coordinator.isOverloadAutoDisableSuppressed())

            // Make primary Deck A exceed budget alongside slow Deck B; global separation must stay
            // enabled while secondary Deck B is shed and stays dry until overlap ends.
            slowPrimary.set(true)
            var ptsB = 0L
            val runsBeforeOverlap = session.runCalls.get()
            repeat(24) {
                sinkA.handleBuffer(makePcm16Buffer(4_096), ptsA, 1)
                ptsA += 92_880L
                sinkB.handleBuffer(makePcm16Buffer(4_096), ptsB, 1)
                ptsB += 92_880L
                Thread.sleep(15)
            }
            assertTrue("Expected overload blocks to run during overlap", session.runCalls.get() - runsBeforeOverlap >= 10)
            assertTrue("Global separation must stay enabled during crossfade overlap", coordinator.snapshot.value.userEnabled)
            assertTrue("No OverloadAutoDisabled event may fire during overlap", events.isEmpty())
            assertEquals(
                "Shed secondary deck must remain IDLE while overlap is still active instead of thrashing",
                SeparationSessionPhase.IDLE,
                sinkB.currentPhase,
            )

            // End overlap: post-overlap grace (4 s) must keep suppressing overload auto-disable,
            // and the degraded secondary deck should re-arm cleanly once stopped.
            sinkB.pause()
            sinkB.reset()
            assertTrue("Degraded secondary deck must re-arm after overlap finishes", sinkB.isAudioOffloadBlocked)
            assertTrue(coordinator.isOverloadAutoDisableSuppressed())

            clockMs.set(3_000L)
            assertTrue(coordinator.isOverloadAutoDisableSuppressed())
            repeat(12) {
                sinkA.handleBuffer(makePcm16Buffer(4_096), ptsA, 1)
                ptsA += 92_880L
                Thread.sleep(15)
            }
            assertTrue("Global separation must remain protected inside post-overlap grace", coordinator.snapshot.value.userEnabled)
            assertTrue("No OverloadAutoDisabled event may fire inside post-overlap grace", events.isEmpty())

            // Once the post-overlap grace expires, sustained single-deck overload must still disable cleanly.
            clockMs.set(5_000L)
            assertFalse(coordinator.isOverloadAutoDisableSuppressed())
            for (i in 0 until 30) {
                if (!coordinator.snapshot.value.userEnabled && events.isNotEmpty()) break
                sinkA.handleBuffer(makePcm16Buffer(4_096), ptsA, 1)
                ptsA += 92_880L
                Thread.sleep(15)
            }
            assertFalse("Sustained overload after post-overlap grace must disable separation", coordinator.snapshot.value.userEnabled)
            assertEquals(1, events.filterIsInstance<SeparationPlaybackEvent.OverloadAutoDisabled>().size)
        } finally {
            collectJob.cancel()
            coordinator.release()
        }
    }
}
