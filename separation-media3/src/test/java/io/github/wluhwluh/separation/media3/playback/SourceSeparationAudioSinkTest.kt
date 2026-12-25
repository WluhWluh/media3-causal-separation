package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.core.runtime.SourceSeparationInferenceSession
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import android.net.Uri
import androidx.annotation.OptIn
import androidx.media3.common.AudioAttributes
import androidx.media3.common.AuxEffectInfo
import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.common.MimeTypes
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioOffloadSupport
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.source.MediaSource
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SeparationUnsupportedReason
import io.github.wluhwluh.separation.media3.model.UnsupportedNoticeTrigger
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

@OptIn(UnstableApi::class)
class SourceSeparationAudioSinkTest {
    private companion object {
        val TEST_MODEL_SPEC = PinnedReleaseModelSpec(
            modelId = "bs-locorg-unified-200kT-custom-fp16",
            contractId = BsLocoRgModelContract.CONTRACT_ID,
            releaseTag = "v2.0.0",
            assetFileName = "unified-200kT-p3-custom-fp16.tflite",
            primaryUrl = "https://example.invalid/unified-200kT-p3-custom-fp16.tflite",
            expectedByteSize = 2_649_928L,
            expectedSha256 = "5e425ce25227182c5a51db4931dcaa87881146c2cb0bce77879b3881818f1a45",
        )
    }

    // -------------------------------------------------------------------------
    // Deterministic Test Doubles
    // -------------------------------------------------------------------------

    private class FakeInnerAudioSink : AudioSink {
        var activeListener: AudioSink.Listener? = null
        var configuredConfigs = mutableListOf<AudioSink.AudioSinkConfig>()
        var outputStreamOffsets = mutableListOf<Long>()
        var events = mutableListOf<String>()
        var playToEosCount = 0
        var flushCount = 0
        var discontinuityCount = 0
        var writtenBytesTotal = 0L
        var writtenChunks = mutableListOf<Pair<Long, ByteArray>>() // (ptsUs, bytes)

        var bufferSizeUs: Long = 500_000L
        var currentPositionUs: Long = AudioSink.CURRENT_POSITION_NOT_SET
        var rejectNextHandleBufferCount: Int = 0
        var deferPlayToEndOfStreamCount: Int = 0
        var lastRejectedBufferRef: ByteBuffer? = null
        var enforceReferenceIdentity: Boolean = true
        var playing: Boolean = false
        var ended: Boolean = false
        var supportedDirectMimes: MutableSet<String> = mutableSetOf(
            MimeTypes.AUDIO_RAW,
            MimeTypes.AUDIO_AC3,
            MimeTypes.AUDIO_AC4,
        )

        private var playbackParams: PlaybackParameters = PlaybackParameters.DEFAULT
        private var skipSilence: Boolean = false
        private var audioAttrs: AudioAttributes = AudioAttributes.DEFAULT

        override fun setListener(listener: AudioSink.Listener) {
            this.activeListener = listener
        }

        override fun supportsFormat(format: Format): Boolean =
            getFormatSupport(format) != AudioSink.SINK_FORMAT_UNSUPPORTED

        override fun getFormatSupport(format: Format): Int {
            return if (format.sampleMimeType in supportedDirectMimes) {
                AudioSink.SINK_FORMAT_SUPPORTED_DIRECTLY
            } else {
                AudioSink.SINK_FORMAT_UNSUPPORTED
            }
        }

        override fun getFormatOffloadSupport(format: Format): AudioOffloadSupport =
            AudioOffloadSupport.Builder()
                .setIsFormatSupported(true)
                .setIsGaplessSupported(true)
                .setIsSpeedChangeSupported(true)
                .build()

        override fun getCurrentPositionUs(sourceEnded: Boolean): Long = currentPositionUs

        override fun configure(audioSinkConfig: AudioSink.AudioSinkConfig) {
            configuredConfigs.add(audioSinkConfig)
            events.add("configure:${audioSinkConfig.mediaPeriodId?.periodUid}:${audioSinkConfig.format.sampleRate}:${audioSinkConfig.format.channelCount}")
        }

        override fun setOutputStreamOffsetUs(outputStreamOffsetUs: Long) {
            outputStreamOffsets.add(outputStreamOffsetUs)
            events.add("offset:$outputStreamOffsetUs")
        }

        override fun play() {
            playing = true
            events.add("play")
        }

        override fun pause() {
            playing = false
        }

        override fun handleDiscontinuity() {
            discontinuityCount++
            events.add("discontinuity")
        }

        override fun handleBuffer(
            buffer: ByteBuffer,
            presentationTimeUs: Long,
            encodedAccessUnitCount: Int,
        ): Boolean {
            val prevRejected = lastRejectedBufferRef
            if (enforceReferenceIdentity && prevRejected != null) {
                assertSame("DefaultAudioSink requires exact same ByteBuffer on retry", prevRejected, buffer)
            }
            if (rejectNextHandleBufferCount > 0) {
                rejectNextHandleBufferCount--
                lastRejectedBufferRef = buffer
                return false
            }
            lastRejectedBufferRef = null
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)
            writtenBytesTotal += bytes.size
            writtenChunks.add(presentationTimeUs to bytes)
            events.add("write:$presentationTimeUs:${bytes.size}")
            return true
        }

        override fun playToEndOfStream() {
            playToEosCount++
            if (deferPlayToEndOfStreamCount > 0) {
                deferPlayToEndOfStreamCount--
                events.add("eos_deferred")
                return
            }
            ended = true
            events.add("eos")
        }

        override fun isEnded(): Boolean = ended

        override fun hasPendingData(): Boolean = writtenBytesTotal > 0L

        override fun setPlaybackParameters(playbackParameters: PlaybackParameters) {
            playbackParams = playbackParameters
        }

        override fun getPlaybackParameters(): PlaybackParameters = playbackParams
        override fun setSkipSilenceEnabled(skipSilenceEnabled: Boolean) {
            skipSilence = skipSilenceEnabled
        }

        override fun getSkipSilenceEnabled(): Boolean = skipSilence
        override fun setAudioAttributes(audioAttributes: AudioAttributes) {
            audioAttrs = audioAttributes
        }

        override fun getAudioAttributes(): AudioAttributes = audioAttrs
        override fun setAudioSessionId(audioSessionId: Int) = Unit
        override fun setAuxEffectInfo(auxEffectInfo: AuxEffectInfo) = Unit
        override fun getAudioTrackBufferSizeUs(): Long = bufferSizeUs
        override fun enableTunnelingV21() = Unit
        override fun disableTunneling() = Unit
        override fun setVolume(volume: Float) = Unit

        override fun flush() {
            flushCount++
            lastRejectedBufferRef = null
            writtenBytesTotal = 0L
            ended = false
            events.add("flush")
        }

        override fun reset() {
            flush()
        }
    }

    private class FakeTrackBridge : SeparationTrackBridge {
        val snoopedByUid = mutableMapOf<Any, SnoopedAudioFormat>()
        var refillTriggers = 0
        var onRefillTriggered: ((AudioSink.Listener?) -> Unit)? = null

        override fun findSnoopedAudioFormat(periodUid: Any?): SnoopedAudioFormat? =
            if (periodUid == null) null else snoopedByUid[periodUid]

        override fun triggerPausedZeroOffsetRefill(listener: AudioSink.Listener?) {
            refillTriggers++
            onRefillTriggered?.invoke(listener)
        }
    }

    private class FakeGraceScheduler : GraceTimerScheduler {
        var lastAction: (() -> Unit)? = null
        var cancelled: Boolean = false

        override fun schedule(delayMs: Long, action: () -> Unit): GraceTimerHandle {
            cancelled = false
            lastAction = action
            return GraceTimerHandle { cancelled = true }
        }

        fun fire() {
            if (!cancelled) lastAction?.invoke()
        }
    }

    private class FakeInferenceSession(
        private val runHook: (() -> Unit)? = null,
        private val vocalScale: Float = 0.5f,
    ) : SourceSeparationInferenceSession {
        override val actualCpuThreads = 4
        val closed = AtomicBoolean(false)
        val resetCount = AtomicInteger(0)
        val runCount = AtomicInteger(0)

        private val lookaheadFloats = BsLocoRgModelContract.LOOKAHEAD_FRAMES * BsLocoRgModelContract.BINS * 4
        private val perPairRing = Array(24) { FloatArray(lookaheadFloats) }

        override fun configurePairCount(pairCount: Int) {
            perPairRing.forEach { it.fill(0.0f) }
        }
        override fun ensurePairCapacity(minPairCount: Int) = Unit
        override fun runPair(
            pairIndex: Int,
            packedInput: FloatArray,
            envInput: FloatArray,
            vocalOutput: FloatArray,
        ) {
            runHook?.invoke()
            // Simulate L=4 lookahead delay + scaled spectrum as vocal so vocal & accomp stay exact.
            val n = minOf(packedInput.size, vocalOutput.size)
            val ring = perPairRing[pairIndex.coerceIn(0, perPairRing.lastIndex)]
            val keep = n - lookaheadFloats
            for (i in 0 until lookaheadFloats) {
                vocalOutput[i] = ring[i] * vocalScale
            }
            for (i in 0 until keep) {
                vocalOutput[lookaheadFloats + i] = packedInput[i] * vocalScale
            }
            System.arraycopy(packedInput, keep, ring, 0, lookaheadFloats)
            runCount.incrementAndGet()
        }

        override fun resetPairCache(pairIndex: Int) {
            perPairRing[pairIndex.coerceIn(0, perPairRing.lastIndex)].fill(0.0f)
        }
        override fun resetCaches() {
            resetCount.incrementAndGet()
            perPairRing.forEach { it.fill(0.0f) }
        }

        override fun close() {
            closed.set(true)
        }
    }

    private class FakeModelRepo : SourceSeparationModelRepository {
        override val pinnedSpec: PinnedReleaseModelSpec = TEST_MODEL_SPEC
        override val transferState: StateFlow<ModelTransferState> = MutableStateFlow(ModelTransferState.Idle)
        override suspend fun inspectLocalModel(): LocalModelState = LocalModelState.Present(
            file = File("test-model.tflite"),
            byteSize = 2_649_928L,
            sha256 = pinnedSpec.expectedSha256,
            hashMatchStatus = HashMatchStatus.MATCHES_PINNED,
        )

        override suspend fun downloadOfficialModel() = Result.failure<LocalModelState.Present>(UnsupportedOperationException())
        override suspend fun downloadModelFromUrl(url: String) = Result.failure<LocalModelState.Present>(UnsupportedOperationException())
        override suspend fun importLocalModel(uri: Uri) = Result.failure<LocalModelState.Present>(UnsupportedOperationException())
        override fun cancelTransfer() = Unit
        override suspend fun deleteLocalModel() = Unit
    }

    private class FakeRuntimeProvider(
        private val createSessionHook: () -> Result<FakeInferenceSession>,
    ) : SourceSeparationRuntimeProvider {
        val createdSessions = CopyOnWriteArrayList<FakeInferenceSession>()

        override suspend fun createSession(modelFile: File, numThreads: Int?): Result<SourceSeparationInferenceSession> {
            return createSessionHook().onSuccess { createdSessions.add(it) }
        }

        override fun release() = Unit
    }

    private class Harness(
        val sessionRunHook: (() -> Unit)? = null,
        val createSessionHook: (() -> Result<FakeInferenceSession>)? = null,
        val vocalScale: Float = 0.5f,
        val passthroughProbe: PassthroughFallbackProbe = DefaultPassthroughFallbackProbe(
            ffmpegSupports = { it == MimeTypes.AUDIO_AC3 },
            mediaCodecHasPcmDecoder = { false },
        ),
        var pausedEligible: Boolean = false,
        @Volatile var overloadSuppressed: Boolean = false,
    ) {
        val inner = FakeInnerAudioSink()
        val trackBridge = FakeTrackBridge()
        val wetRing = WetStemRingBuffer()
        val overloadTracker = SeparationOverloadTracker(isOverloadSuppressed = { overloadSuppressed })
        val calibrator = DownstreamLatencyCalibrator()
        val graceScheduler = FakeGraceScheduler()
        val clockMs = AtomicLong(1_000L)
        val fakeClockNs = AtomicLong(0L)

        val readyLatch = AtomicInteger(0)
        var lastReadyLatch = CountDownLatch(1)
        val stemsProducedCount = AtomicInteger(0)
        val unsupportedEvents = CopyOnWriteArrayList<Pair<SeparationUnsupportedReason, UnsupportedNoticeTrigger>>()
        val overloadEvents = CopyOnWriteArrayList<Int>()
        val overlapContentionCount = AtomicInteger(0)
        val phaseHistory = CopyOnWriteArrayList<SeparationSessionPhase>()
        val phaseAndBlockHistory = CopyOnWriteArrayList<Pair<SeparationSessionPhase, Boolean>>()

        val runtimeProvider = FakeRuntimeProvider {
            createSessionHook?.invoke() ?: Result.success(FakeInferenceSession(sessionRunHook, vocalScale))
        }

        private var sinkRef: SourceSeparationAudioSink? = null
        val sink: SourceSeparationAudioSink
        private val workerPool = SeparationWorkerPool(
            runtimeProvider = runtimeProvider,
            modelRepository = FakeModelRepo(),
            graceTimerScheduler = graceScheduler,
            nanoTimeProvider = fakeClockNs::get,
            threadPrioritySetter = {},
        )
        val executor: SeparationWorkerPool.StreamHandle = workerPool.registerStream(
            wetStemRingBuffer = wetRing,
            overloadTracker = overloadTracker,
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() {
                    readyLatch.incrementAndGet()
                    sinkRef?.onWorkerSessionReady()
                    lastReadyLatch.countDown()
                }

                override fun onStemsProduced(generation: Long, wetReadyCursor: Long) {
                    stemsProducedCount.incrementAndGet()
                }

                override fun onEosDrained(generation: Long, wetReadyCursor: Long) {
                    sinkRef?.onWorkerEosDrained(generation)
                }

                override fun onOverloadDetected(
                    consecutiveCount: Int,
                    lastElapsedMs: Double,
                    effectiveBudgetMs: Double,
                ) {
                    overloadEvents.add(consecutiveCount)
                    sinkRef?.forceDisableImmediately()
                }
            },
        )

        init {
            sink = SourceSeparationAudioSink(
                inner = inner,
                trackBridge = trackBridge,
                passthroughProbe = passthroughProbe,
                workerExecutor = executor,
                wetStemRingBuffer = wetRing,
                overloadTracker = overloadTracker,
                calibrator = calibrator,
                callbacks = object : SeparationSinkCallbacks {
                    override fun onSessionPhaseChanged(phase: SeparationSessionPhase, isAudioOffloadBlocked: Boolean) {
                        phaseHistory.add(phase)
                        phaseAndBlockHistory.add(phase to isAudioOffloadBlocked)
                    }

                    override fun onUnsupportedTrackBypassed(
                        reason: SeparationUnsupportedReason,
                        trigger: UnsupportedNoticeTrigger,
                    ) {
                        unsupportedEvents.add(reason to trigger)
                    }

                    override fun onOverloadDetected(
                        consecutiveCount: Int,
                        lastElapsedMs: Double,
                        effectiveBudgetMs: Double,
                    ) {
                        overloadEvents.add(consecutiveCount)
                    }

                    override fun onOverlapContention() {
                        overlapContentionCount.incrementAndGet()
                    }
                },
                isPausedRefillEligible = { pausedEligible },
                isOverloadAutoDisableSuppressed = { overloadSuppressed },
                clockMs = clockMs::get,
            )
            sinkRef = sink
        }

        fun waitForSessionReady() {
            assertTrue("Session must become ready", lastReadyLatch.await(3, TimeUnit.SECONDS))
        }

        fun waitForWetFrames(minFrames: Int) {
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            while (System.nanoTime() < deadline) {
                val gen = executor.currentGeneration()
                if (wetRing.wetReadyCursor(gen) >= minFrames.toLong()) return
                Thread.sleep(5)
            }
            throw AssertionError("Timed out waiting for $minFrames wet frames")
        }

        fun shutdown() {
            sink.release()
            workerPool.shutdownBlocking()
        }
    }

    private fun pcmConfig(
        periodUid: Any = "track-1",
        sampleRateHz: Int = 44_100,
        channelCount: Int = 2,
        pcmEncoding: Int = C.ENCODING_PCM_16BIT,
        mime: String = MimeTypes.AUDIO_RAW,
        encoderDelay: Int = Format.NO_VALUE,
    ): AudioSink.AudioSinkConfig {
        val fmtBuilder = Format.Builder()
            .setSampleMimeType(mime)
            .setSampleRate(sampleRateHz)
            .setChannelCount(channelCount)
            .setPcmEncoding(pcmEncoding)
        if (encoderDelay != Format.NO_VALUE) {
            fmtBuilder.setEncoderDelay(encoderDelay)
        }
        return AudioSink.AudioSinkConfig.Builder(fmtBuilder.build())
            .setMediaPeriodId(MediaSource.MediaPeriodId(periodUid))
            .build()
    }

    private fun makePcm16Buffer(frames: Int, channelCount: Int = 2, amplitude: Float = 0.4f): ByteBuffer {
        val shorts = ShortArray(frames * channelCount) { (amplitude * 32_767f).toInt().toShort() }
        val buf = ByteBuffer.allocate(shorts.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in shorts) buf.putShort(s)
        buf.flip()
        return buf
    }

    private fun makeSinePcm16Bytes(
        totalFrames: Int,
        sampleRateHz: Int = 44_100,
        channelCount: Int = 2,
        freqHz: Double = 440.0,
        amplitude: Double = 0.6,
    ): ByteArray {
        val buf = ByteBuffer.allocate(totalFrames * channelCount * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (f in 0 until totalFrames) {
            val vL = sin(2.0 * PI * freqHz * f.toDouble() / sampleRateHz.toDouble()) * amplitude
            val vR = sin(2.0 * PI * (freqHz * 1.25) * f.toDouble() / sampleRateHz.toDouble()) * amplitude
            val sL = (vL * 32_767.0).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            val sR = (vR * 32_767.0).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            buf.putShort(sL)
            if (channelCount > 1) {
                buf.putShort(sR)
                for (c in 2 until channelCount) buf.putShort(sL)
            }
        }
        return buf.array()
    }

    private fun slicePcm16Buffer(allBytes: ByteArray, startFrame: Int, frameCount: Int, channelCount: Int = 2): ByteBuffer {
        val frameBytes = channelCount * 2
        val copy = allBytes.copyOfRange(startFrame * frameBytes, (startFrame + frameCount) * frameBytes)
        return ByteBuffer.wrap(copy).order(ByteOrder.LITTLE_ENDIAN)
    }

    private fun concatChunksBytes(chunks: List<Pair<Long, ByteArray>>): ByteArray {
        val total = chunks.sumOf { it.second.size }
        val out = ByteArray(total)
        var offset = 0
        for ((_, bytes) in chunks) {
            bytes.copyInto(out, offset)
            offset += bytes.size
        }
        return out
    }

    private fun meanAbsPcm16(bytes: ByteArray): Double {
        if (bytes.size < 2) return 0.0
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var sum = 0.0
        val count = bytes.size / 2
        repeat(count) {
            sum += abs(bb.short.toDouble()) / 32_768.0
        }
        return sum / count.toDouble()
    }

    // -------------------------------------------------------------------------
    // Tests covering all real-time playback state-machine contracts
    // -------------------------------------------------------------------------

    @Test
    fun hotPrefillEmitsWetOnFirstBlockAndSlowColdStartFallsBackToPrimeDryAt60Ms() {
        // Part 1: hot session enters RUN_WET cleanly without leaking dry audio.
        val hot = Harness()
        try {
            hot.sink.configure(pcmConfig("hot-1"))
            hot.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            hot.waitForSessionReady()
            hot.sink.play()
            hot.sink.flush()

            assertEquals(SourceSeparationAudioSink.SinkState.PREFILL_WET, hot.sink.currentState)
            assertFalse("hasPendingData must stay false before Block 0 writes", hot.sink.hasPendingData())

            assertTrue(hot.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            hot.waitForWetFrames(512)
            // Next handleBuffer transitions PREFILL_WET -> RUN_WET and emits wet frames.
            assertTrue(hot.sink.handleBuffer(makePcm16Buffer(1_024), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, hot.sink.currentState)
            assertTrue(hot.inner.writtenBytesTotal > 0L)
        } finally {
            hot.shutdown()
        }

        // Part 2: slow cold load (> 60 ms) falls back to PRIME_DRY so startup never stalls.
        val blockCreate = CountDownLatch(1)
        val slow = Harness(
            createSessionHook = {
                blockCreate.await(3, TimeUnit.SECONDS)
                Result.success(FakeInferenceSession())
            },
        )
        try {
            slow.sink.configure(pcmConfig("slow-1"))
            slow.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            slow.sink.play()
            slow.sink.flush()

            assertTrue(slow.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.PREFILL_WET, slow.sink.currentState)

            // Advance 65 ms after first non-empty frame -> must degrade to PRIME_DRY immediately.
            slow.clockMs.addAndGet(65L)
            assertTrue(slow.sink.handleBuffer(makePcm16Buffer(2_048), 46_439L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.PRIME_DRY, slow.sink.currentState)
            assertTrue("PRIME_DRY must write dry audio immediately", slow.inner.writtenBytesTotal > 0L)
        } finally {
            blockCreate.countDown()
            slow.shutdown()
        }
    }

    @Test
    fun networkTtfbDelayAfterFlushDoesNotPrematurelyExpire60MsPrefillBudget() {
        val runGate = CountDownLatch(1)
        val h = Harness(
            sessionRunHook = { runGate.await(5, TimeUnit.SECONDS) },
        )
        try {
            h.sink.configure(pcmConfig("remote-track"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Simulate 300 ms HTTP Range TTFB delay BEFORE any non-empty PCM arrives.
            h.clockMs.addAndGet(300L)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 5_000_000L, 1))

            // Still within 60 ms of first non-empty frame arrival -> must remain in PREFILL_WET!
            assertEquals(SourceSeparationAudioSink.SinkState.PREFILL_WET, h.sink.currentState)
            runGate.countDown()
            h.waitForWetFrames(512)
            h.clockMs.addAndGet(15L)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 5_092_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
        } finally {
            runGate.countDown()
            h.shutdown()
        }
    }

    @Test
    fun pausedZeroOffsetRefillToleratesThreeFlushesAndGuardsHasPendingDataUntilFilled() {
        val h = Harness(pausedEligible = false)
        try {
            val rendererListener = object : AudioSink.Listener {
                override fun onPositionDiscontinuity() = Unit
                override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) = Unit
                override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) = Unit
            }
            h.sink.setListener(rendererListener)
            h.sink.configure(pcmConfig("paused-track"))
            // Buffer some dry audio into inner before pausing.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            h.sink.pause()

            // Guard check: when not paused-ready-seekable (e.g., IDLE/ENDED/non-seekable), NEVER trigger refill.
            h.pausedEligible = false
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            assertEquals(0, h.trackBridge.refillTriggers)

            // Disable back to BYPASS, then enable while paused-ready-seekable!
            h.sink.forceDisableImmediately()
            h.sink.flush()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            h.sink.pause()

            // Simulate Media3 seekToCurrentPosition(true) firing 3 consecutive flush() calls!
            h.trackBridge.onRefillTriggered = {
                h.sink.flush()
                h.sink.flush()
                h.sink.flush()
            }
            h.lastReadyLatch = CountDownLatch(1)
            h.pausedEligible = true
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            // Force ready callback check if session became ready asynchronously.
            assertEquals(1, h.trackBridge.refillTriggers)
            assertEquals(SourceSeparationAudioSink.SinkState.PREFILL_WET, h.sink.currentState)
            assertFalse(
                "hasPendingData must remain false during paused wet prefill to avoid 1000 ms sleep trap",
                h.sink.hasPendingData(),
            )

            // Feed enough frames so wet output fills the 500 ms paused target (~22,050 frames @ 44.1 kHz).
            // Retry on dryRing backpressure (600 ms lead window = 26,460 frames < 7 * 4,096 = 28,672)
            // just like Media3's MediaCodecAudioRenderer polling loop while the worker drains wet frames.
            var ptsUs = 0L
            for (block in 0 until 7) {
                val buf = makePcm16Buffer(4_096)
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
                while (!h.sink.handleBuffer(buf, ptsUs, 1)) {
                    assertTrue("Timed out feeding paused refill block $block", System.nanoTime() < deadline)
                    Thread.sleep(5)
                }
                ptsUs += SourceSeparationAudioSink.framesToDurationUs(4_096L, 44_100)
                if (block == 1) {
                    // Midway check: even after some wet frames (< 500 ms) reach inner, hasPendingData()
                    // must remain false until the full paused refill target is satisfied.
                    h.waitForWetFrames(4_096)
                    assertFalse(
                        "hasPendingData must remain false while paused refill is still below target",
                        h.sink.hasPendingData(),
                    )
                }
            }
            h.waitForWetFrames(23_000)

            // Pump once more so wet frames are written to inner until target 500 ms fills.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), ptsUs, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            assertTrue("Once wet buffer filled, hasPendingData releases STATE_READY", h.sink.hasPendingData())
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun midPlaybackEnableAbsorbsLeadAndManualDisableEnters15sGraceUnityThenDrains() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("mid-enable"))
            h.sink.play()
            // Play in BYPASS first so dry audio is already in inner.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)

            // Enable mid-playback without flushing inner AudioTrack.
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 46_439L, 1))
            assertEquals(0, h.inner.flushCount)
            assertEquals(SourceSeparationAudioSink.SinkState.ABSORB_LEAD, h.sink.currentState)

            // Burst enough lead (~8192 frames) and wait for wet frames -> transitions to RUN_WET.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 139_319L, 1))
            h.waitForWetFrames(512)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 232_199L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Manual disable -> enters GRACE_UNITY (session stays hot, offload still blocked).
            h.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 325_079L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.GRACE_UNITY, h.sink.currentState)
            assertTrue(h.sink.isAudioOffloadBlocked)
            assertTrue(h.executor.isSessionReady)

            // Reopen within 15 s -> cancels grace timer and returns immediately to RUN_WET.
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            assertTrue(h.graceScheduler.cancelled)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 348_299L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            assertEquals(1, h.runtimeProvider.createdSessions.size)

            // Disable again and let 15 s grace expire -> drains dry frames cleanly into BYPASS & releases session.
            h.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 371_519L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.GRACE_UNITY, h.sink.currentState)

            h.graceScheduler.fire()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 394_739L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)
            assertFalse(h.sink.isAudioOffloadBlocked)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun calibratedThrottlingRespectsAdvancingAndIgnoresUpstreamStarvationUnderruns() {
        val h = Harness()
        try {
            val rendererListener = object : AudioSink.Listener {
                override fun onPositionDiscontinuity() = Unit
                override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) = Unit
                override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) = Unit
            }
            h.sink.setListener(rendererListener)
            h.sink.configure(pcmConfig("throttle-track"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.25f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Enter RUN_WET.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            h.waitForWetFrames(512)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Before advancing, getAudioTrackBufferSizeUs() is NOT capped to 80 ms.
            assertEquals(500_000L, h.sink.getAudioTrackBufferSizeUs())

            // Simulate 4 full-buffer samples spanning 300 ms with 200 ms downstream latency.
            for (i in 0 until 4) {
                h.clockMs.addAndGet(200L)
                h.inner.currentPositionUs = 500_000L
                // Make lastWrittenEndPtsUs - innerPosUs = 700 ms (innerBuf 500 ms + downstream 200 ms).
                h.inner.rejectNextHandleBufferCount = 1
                h.sink.handleBuffer(makePcm16Buffer(2_048), 185_759L + i * 46_439L, 1)
                h.waitForWetFrames(512 + (i + 1) * 2_048)
                h.inner.rejectNextHandleBufferCount = 0
                h.sink.handleBuffer(makePcm16Buffer(1_024), 400_000L + i * 23_219L, 1)
            }
            // Once advancing, steady-state buffer size cap drops to 80 ms.
            assertTrue(h.calibrator.hasStartedAdvancing)
            assertEquals(40_000L, h.sink.getAudioTrackBufferSizeUs())

            // Upstream empty-input starvation: fire onUnderrun while NOT actively throttled -> calibrator ignores it!
            val underrunsBefore = h.calibrator.underrunCount
            h.inner.activeListener!!.onUnderrun(88_200, 500L, 600L)
            assertEquals("Unthrottled / starvation underrun must not relax calibrator", underrunsBefore, h.calibrator.underrunCount)
            assertTrue("Empty-input starvation must not trigger CPU overload", h.overloadEvents.isEmpty())
            // Cross-thread output route change must re-arm calibration safely on the next audio call.
            h.sink.notifyAudioRouteChanged()
            h.sink.handleBuffer(makePcm16Buffer(1_024), 700_000L, 1)
            assertTrue(h.calibrator.isCalibrationArmed)
            assertFalse(h.calibrator.isCalibrated)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun innerPendingBufferPreservesExactReferenceAndPlayToEndOfStreamIsIdempotentWithHardTimeout() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("eos-track"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.5f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Feed 4096 frames and wait for Block 0.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            h.waitForWetFrames(512)

            // Reject first inner.handleBuffer() -> FakeInnerAudioSink asserts exact `===` same ByteBuffer on retry!
            h.inner.rejectNextHandleBufferCount = 1
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 92_879L, 1))
            assertNotNull(h.inner.lastRejectedBufferRef)

            // Repeatedly invoke playToEndOfStream() 10 times (matching Media3 end-of-playlist behavior).
            repeat(10) {
                h.sink.playToEndOfStream()
                Thread.sleep(10)
            }
            assertTrue("Track must finish EOS cleanly", h.sink.isEnded())
            assertEquals("inner.playToEndOfStream() must be forwarded exactly once", 1, h.inner.playToEosCount)
        } finally {
            h.shutdown()
        }

        // Verify 2000 ms EOS hard timeout flushes remaining dry frames without hanging even if worker stalls.
        val stallWorker = CountDownLatch(1)
        val stalled = Harness(sessionRunHook = { stallWorker.await(5, TimeUnit.SECONDS) })
        try {
            stalled.sink.configure(pcmConfig("eos-timeout"))
            stalled.sink.setSeparationEnabled(enabled = true, blend = 0.5f)
            stalled.waitForSessionReady()
            stalled.sink.play()
            stalled.sink.flush()

            assertTrue(stalled.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            stalled.sink.playToEndOfStream()
            assertFalse(stalled.sink.isEnded())

            // Advance past 2000 ms hard timeout -> dry remainder flushes immediately and EOS completes.
            stalled.clockMs.addAndGet(2_100L)
            stalled.sink.playToEndOfStream()
            assertTrue(stalled.sink.isEnded())
            assertEquals(1, stalled.inner.playToEosCount)
            assertTrue(stalled.inner.writtenBytesTotal > 0L)
        } finally {
            stallWorker.countDown()
            stalled.shutdown()
        }
    }

    @Test
    fun gaplessThreeWayConfigureDispatchPreservesCausalStateAndSetListenerContinuity() {
        val h = Harness()
        try {
            val listener1Underruns = AtomicInteger(0)
            val listener2Underruns = AtomicInteger(0)
            val l1 = object : AudioSink.Listener {
                override fun onPositionDiscontinuity() = Unit
                override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) {
                    listener1Underruns.incrementAndGet()
                }

                override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) = Unit
            }
            val l2 = object : AudioSink.Listener {
                override fun onPositionDiscontinuity() = Unit
                override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) {
                    listener2Underruns.incrementAndGet()
                }

                override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) = Unit
            }

            h.sink.setListener(l1)
            val cfgA = pcmConfig("track-A", sampleRateHz = 44_100, channelCount = 2)
            h.sink.configure(cfgA)
            h.sink.setSeparationEnabled(enabled = true, blend = 0.5f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            val session = h.runtimeProvider.createdSessions.single()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            h.waitForWetFrames(512)
            val resetsAfterTrackA = session.resetCount.get()

            // Path A: duplicate configure() on same periodUid ("track-A") must NOT reset causal engine.
            h.sink.configure(cfgA)
            assertEquals(resetsAfterTrackA, session.resetCount.get())

            // Path B: same-format gapless transition (offset -> handleDiscontinuity -> configure track-B).
            val cfgB = pcmConfig("track-B", sampleRateHz = 44_100, channelCount = 2)
            h.sink.setOutputStreamOffsetUs(10_000_000L)
            h.sink.handleDiscontinuity()
            h.sink.configure(cfgB)

            // Feed track-B frames so writeCursor crosses track-A -> track-B boundary.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 10_000_000L, 1))
            h.waitForWetFrames(4_608)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 10_092_879L, 1))

            assertEquals("Same-format gapless must never reset causal engine", resetsAfterTrackA, session.resetCount.get())
            assertTrue("Paired offset must be forwarded at boundary", 10_000_000L in h.inner.outputStreamOffsets)
            assertTrue("Track B config must be forwarded at boundary", h.inner.configuredConfigs.any { it.mediaPeriodId?.periodUid == "track-B" })
            assertEquals(1, h.inner.discontinuityCount)

            val offsetIdx = h.inner.events.indexOf("offset:10000000")
            val discIdx = h.inner.events.indexOf("discontinuity")
            val cfgBIdx = h.inner.events.indexOf("configure:track-B:44100:2")
            assertTrue("Offset must precede discontinuity", offsetIdx in 0 until discIdx)
            assertTrue("Discontinuity must precede same-format configure", discIdx in 0 until cfgBIdx)

            // Duplicate configure on track-B preceded by a new offset must still forward the offset
            // once wet output crosses the boundary at frame 10,240 (needs 4th block: 16,384 - 3,584 = 12,800).
            h.sink.setOutputStreamOffsetUs(10_500_000L)
            h.sink.configure(cfgB)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 10_139_318L, 1))
            h.waitForWetFrames(8_704)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 10_232_197L, 1))
            h.waitForWetFrames(12_800)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 10_278_637L, 1))
            assertTrue("Duplicate configure must preserve preceding offset", 10_500_000L in h.inner.outputStreamOffsets)

            // Path C: cross-format gapless transition (44.1k 2ch -> 48k 6ch) drains track-B before configuring track-C.
            val cfgC = pcmConfig("track-C", sampleRateHz = 48_000, channelCount = 6)
            h.sink.setOutputStreamOffsetUs(20_000_000L)
            h.sink.configure(cfgC)

            // Wait for track-B EOS drain to complete on worker, then feed track-C first buffer.
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            var trackCAccepted = false
            while (System.nanoTime() < deadline && !trackCAccepted) {
                trackCAccepted = h.sink.handleBuffer(makePcm16Buffer(1_024, channelCount = 6), 20_000_000L, 1)
                if (!trackCAccepted) Thread.sleep(10)
            }
            assertTrue("Cross-format transition must complete and accept track C", trackCAccepted)
            assertTrue(h.inner.configuredConfigs.any { it.mediaPeriodId?.periodUid == "track-C" })

            // setListener swap across renderers preserves outer wrapper and routes callbacks to l2.
            val outerWrapper = h.inner.activeListener
            h.sink.setListener(l2)
            assertSame("Outer intercepting listener wrapper must stay continuous", outerWrapper, h.inner.activeListener)
            outerWrapper!!.onUnderrun(88_200, 500L, 500L)
            assertEquals(0, listener1Underruns.get())
            assertEquals(1, listener2Underruns.get())
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun opusAmbisonicsEntersBypassUnsupportedAutoRecoversAndPassthroughFallbackRespectsTvFormats() {
        val h = Harness()
        try {
            // Snoop Opus FOA Ambisonics (mapping_family = 2) before configure() arrives.
            h.trackBridge.snoopedByUid["opus-foa"] = SnoopedAudioFormat(
                sampleMimeType = MimeTypes.AUDIO_OPUS,
                opusMappingFamily = 2,
                isOpusAmbisonics = true,
            )

            h.sink.configure(pcmConfig("opus-foa", sampleRateHz = 48_000, channelCount = 4))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)

            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS_UNSUPPORTED, h.sink.currentState)
            assertEquals(SeparationSessionPhase.BYPASS_UNSUPPORTED, h.sink.currentPhase)
            assertTrue("Offload stays blocked while switch remains ON", h.sink.isAudioOffloadBlocked)
            assertEquals(
                SeparationUnsupportedReason.OPUS_AMBISONICS to UnsupportedNoticeTrigger.ENABLED_ON_UNSUPPORTED_TRACK,
                h.unsupportedEvents.last(),
            )

            // While active: FFmpeg-backed AC-3 is intercepted for PCM decode; TV passthrough-only AC-4 stays playable!
            val ac3Fmt = Format.Builder().setSampleMimeType(MimeTypes.AUDIO_AC3).build()
            val ac4Fmt = Format.Builder().setSampleMimeType(MimeTypes.AUDIO_AC4).build()
            assertFalse("AC-3 with FFmpeg PCM fallback must block passthrough", h.sink.supportsFormat(ac3Fmt))
            assertTrue("AC-4 without local PCM fallback must keep passthrough", h.sink.supportsFormat(ac4Fmt))
            assertEquals(AudioOffloadSupport.DEFAULT_UNSUPPORTED, h.sink.getFormatOffloadSupport(ac3Fmt))

            // Switching to a supported stereo FLAC automatically recovers into PREFILL_WET!
            h.sink.flush()
            h.sink.configure(pcmConfig("stereo-flac", sampleRateHz = 44_100, channelCount = 2))
            assertEquals(SourceSeparationAudioSink.SinkState.PREFILL_WET, h.sink.currentState)
            h.waitForSessionReady()

            // Force disable skips GRACE_UNITY and immediately returns to BYPASS.
            h.sink.forceDisableImmediately()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 0L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)
            assertFalse(h.sink.isAudioOffloadBlocked)
            assertTrue("In BYPASS, passthrough AC-3 is restored", h.sink.supportsFormat(ac3Fmt))
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun pausedDisableGraceExpiryAndForceDisableImmediatelyPublishPhaseAndReleaseOffload() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("paused-grace"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            h.waitForWetFrames(512)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Pause while in RUN_WET, then manually disable -> immediately reflects GRACE_UNITY while paused.
            h.sink.pause()
            h.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            assertEquals(SeparationSessionPhase.GRACE_UNITY, h.sink.currentPhase)
            assertTrue("Offload stays blocked during paused 15 s grace", h.sink.isAudioOffloadBlocked)

            // 15 s grace expires while still paused -> immediately releases offload and publishes IDLE.
            h.graceScheduler.fire()
            assertEquals(SeparationSessionPhase.IDLE, h.sink.currentPhase)
            assertFalse("Offload lock must release immediately on paused grace expiry", h.sink.isAudioOffloadBlocked)

            // Re-enable, resume into RUN_WET, pause again, then forceDisableImmediately -> instant release.
            h.lastReadyLatch = CountDownLatch(1)
            h.sink.play()
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 139_318L, 1))
            h.waitForWetFrames(4_096)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 232_197L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            h.sink.pause()
            h.sink.forceDisableImmediately()
            assertEquals(SeparationSessionPhase.IDLE, h.sink.currentPhase)
            assertFalse("forceDisableImmediately must release offload while paused", h.sink.isAudioOffloadBlocked)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun coldEnableWhileBypassInnerBufferIsPendingFinishesRetryBeforeEnteringAbsorbLead() {
        val sessionGate = CountDownLatch(1)
        val h = Harness(
            createSessionHook = {
                sessionGate.await(5, TimeUnit.SECONDS)
                Result.success(FakeInferenceSession())
            },
        )
        try {
            h.sink.configure(pcmConfig("cold-pending-bypass"))
            h.sink.play()

            // First buffer accepted so inner AudioTrack holds buffered dry audio.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)

            // Steady-state full AudioTrack: inner rejects codecBuf twice, caching inputBuffer === codecBuf.
            h.inner.rejectNextHandleBufferCount = 2
            val pendingCodecBuf = makePcm16Buffer(2_048)
            assertFalse(h.sink.handleBuffer(pendingCodecBuf, 46_439L, 1))
            assertSame(pendingCodecBuf, h.inner.lastRejectedBufferRef)

            // Cold-enable separation while inner still holds pendingCodecBuf (session compiling in background).
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)

            // Retry #1 still rejected -> must forward exact pendingCodecBuf to inner and stay in BYPASS.
            assertFalse(h.sink.handleBuffer(pendingCodecBuf, 46_439L, 1))
            assertSame(pendingCodecBuf, h.inner.lastRejectedBufferRef)
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)

            // Retry #2 accepted -> inner clears inputBuffer without flushing.
            assertTrue(h.sink.handleBuffer(pendingCodecBuf, 46_439L, 1))
            assertEquals(null, h.inner.lastRejectedBufferRef)

            // Next fresh codec buffer consumes deferred Enable -> ABSORB_LEAD -> timeout to PRIME_DRY
            // writes outputByteBuffer to inner with zero DefaultAudioSink reference-identity failure.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.ABSORB_LEAD, h.sink.currentState)
            assertEquals(0, h.inner.flushCount)

            h.clockMs.addAndGet(SourceSeparationAudioSink.DEFAULT_ABSORB_LEAD_WAIT_MAX_MS + 10L)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 185_759L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.PRIME_DRY, h.sink.currentState)
            assertEquals(0, h.inner.flushCount)

            // Once cold session finishes compiling, wet frames anchor at writeCursor (8192) and overtake
            // PRIME_DRY writeCursor once block 2 finishes (8192 + 4608 = 12800 > 12288) to promote to RUN_WET.
            sessionGate.countDown()
            h.waitForSessionReady()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 278_639L, 1))
            h.waitForWetFrames(8_192 + 512)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 371_519L, 1))
            h.waitForWetFrames(8_192 + 4_608)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 464_399L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
        } finally {
            sessionGate.countDown()
            h.shutdown()
        }
    }

    @Test
    fun drainToBypassCompletesPromptlyWithoutReabsorbingNewInput() {
        val sessionGate = CountDownLatch(1)
        val h = Harness(
            createSessionHook = {
                sessionGate.await(5, TimeUnit.SECONDS)
                Result.success(FakeInferenceSession())
            },
        )
        try {
            h.sink.configure(pcmConfig("drain-track"))
            h.sink.play()
            // Write one dry buffer first so enabling separation enters mid-playback ABSORB_LEAD.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)

            // Buffer dry frames in ABSORB_LEAD, then force-disable while inner temporarily rejects writes.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 46_439L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.ABSORB_LEAD, h.sink.currentState)

            h.inner.rejectNextHandleBufferCount = 1
            h.sink.forceDisableImmediately()

            val nextCodecBuf = makePcm16Buffer(2_048)
            val beforeRemaining = nextCodecBuf.remaining()
            assertFalse(h.sink.handleBuffer(nextCodecBuf, 139_319L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.DRAIN_TO_BYPASS, h.sink.currentState)
            assertEquals(
                "Incoming buffer must not be re-absorbed into dryRing while draining",
                beforeRemaining,
                nextCodecBuf.remaining(),
            )

            // Once inner accepts writes again, dryRing drains completely to BYPASS and forwards nextCodecBuf.
            assertTrue(h.sink.handleBuffer(nextCodecBuf, 139_319L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)
            assertEquals(0, nextCodecBuf.remaining())
        } finally {
            sessionGate.countDown()
            h.shutdown()
        }
    }

    @Test
    fun playToEndOfStreamDrainsDrainToBypassAndForwardsEosOnce() {
        val sessionGate = CountDownLatch(1)
        val h = Harness(
            createSessionHook = {
                sessionGate.await(5, TimeUnit.SECONDS)
                Result.success(FakeInferenceSession())
            },
        )
        try {
            h.sink.configure(pcmConfig("drain-eos-track"))
            h.sink.play()
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 0L, 1))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)

            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 46_439L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.ABSORB_LEAD, h.sink.currentState)

            h.inner.rejectNextHandleBufferCount = 1
            h.sink.forceDisableImmediately()

            // First playToEndOfStream() cannot finish while inner still rejects writes.
            h.sink.playToEndOfStream()
            assertEquals(SourceSeparationAudioSink.SinkState.DRAIN_TO_BYPASS, h.sink.currentState)
            assertEquals(0, h.inner.playToEosCount)

            // Next call drains remaining dryRing into BYPASS and forwards EOS exactly once.
            h.sink.playToEndOfStream()
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h.sink.currentState)
            assertEquals(1, h.inner.playToEosCount)
            assertTrue(h.sink.isEnded())
        } finally {
            sessionGate.countDown()
            h.shutdown()
        }
    }

    // -------------------------------------------------------------------------
    // Paused In-Memory Inner Remix (Zero-Rewarm Blend Commit & Disable)
    // -------------------------------------------------------------------------

    @Test
    fun pausedBlendCommitRemixesUnplayedInnerFramesWithoutResettingCausalCaches() {
        val h = Harness(vocalScale = 0.25f, pausedEligible = true)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            h.sink.configure(pcmConfig("paused-blend"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Feed 4 blocks (16,384 frames) at blend = 0.0 (vocal = 0.25 * dry) into RUN_WET.
            var fedFrames = 0
            repeat(4) { block ->
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fedFrames.toLong(), 44_100)
                assertTrue(h.sink.handleBuffer(slicePcm16Buffer(allPcm, fedFrames, 4_096), ptsUs, 1))
                fedFrames += 4_096
                h.waitForWetFrames(maxOf(512, fedFrames - 3_584))
            }
            // One extra pump so wet frames up through ~14,848 frames are written into inner.
            assertTrue(
                h.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fedFrames, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fedFrames.toLong(), 44_100),
                    1,
                ),
            )
            fedFrames += 1_024
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            val wBeforePause = (h.inner.writtenBytesTotal / 4L).toInt()
            assertTrue("Expected > 10,000 wet frames written before pause, got $wBeforePause", wBeforePause > 10_000)
            val prePauseMeanAbs = meanAbsPcm16(concatChunksBytes(h.inner.writtenChunks))

            val session = h.runtimeProvider.createdSessions.single()
            val resetsBefore = session.resetCount.get()
            val flushesBefore = h.inner.flushCount

            // Pause at F_play = 4,096 (leaving [4,096, W) unplayed inside inner).
            val fPlay = 4_096
            val fPlayPtsUs = SourceSeparationAudioSink.framesToDurationUs(fPlay.toLong(), 44_100)
            h.sink.pause()
            h.inner.currentPositionUs = fPlayPtsUs

            // Preview while paused must NOT flush or trigger TrackSelector refill.
            h.sink.setUserBlend(1.0f, isCommit = false)
            assertEquals(flushesBefore, h.inner.flushCount)
            assertEquals(0, h.trackBridge.refillTriggers)

            // Commit while paused still defers work until play() with zero TrackSelector refill.
            h.sink.setUserBlend(1.0f, isCommit = true)
            assertEquals(flushesBefore, h.inner.flushCount)
            assertEquals(0, h.trackBridge.refillTriggers)

            val chunksBeforePlay = h.inner.writtenChunks.size
            val eventsBeforePlay = h.inner.events.size
            h.sink.play()

            // Verify single inner-only flush + in-memory remix BEFORE inner.play(), zero cache reset!
            assertEquals(flushesBefore + 1, h.inner.flushCount)
            assertEquals(0, h.trackBridge.refillTriggers)
            assertEquals("Causal caches must never reset on paused blend commit", resetsBefore, session.resetCount.get())
            assertEquals(1, h.runtimeProvider.createdSessions.size)
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            val newEvents = h.inner.events.subList(eventsBeforePlay, h.inner.events.size)
            val flushIdx = newEvents.indexOf("flush")
            val firstWriteIdx = newEvents.indexOfFirst { it.startsWith("write:") }
            val playIdx = newEvents.indexOf("play")
            assertTrue("flush must precede remixed writes ($newEvents)", flushIdx in 0 until firstWriteIdx)
            assertTrue("remixed writes must precede inner.play() ($newEvents)", firstWriteIdx in 0 until playIdx)

            val remixedChunks = h.inner.writtenChunks.subList(chunksBeforePlay, h.inner.writtenChunks.size)
            assertEquals(fPlayPtsUs, remixedChunks.first().first)
            val remixedBytes = concatChunksBytes(remixedChunks)
            assertEquals("Remixed frame count must cover exact [F_play, W)", (wBeforePause - fPlay) * 4, remixedBytes.size)

            // blend=1.0 (accomp = 0.75 * dry) must be ~3x louder than blend=0.0 (vocal = 0.25 * dry).
            val remixedMeanAbs = meanAbsPcm16(remixedBytes)
            assertTrue(
                "Expected remixed blend=1.0 meanAbs ($remixedMeanAbs) > 2.2x blend=0.0 ($prePauseMeanAbs)",
                remixedMeanAbs > prePauseMeanAbs * 2.2,
            )

            // Next handleBuffer() resumes seamlessly at exact frame W with blend=1.0.
            val chunksBeforeResume = h.inner.writtenChunks.size
            assertTrue(
                h.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fedFrames, 4_096),
                    SourceSeparationAudioSink.framesToDurationUs(fedFrames.toLong(), 44_100),
                    1,
                ),
            )
            // 5 full 4096-frame blocks (20,480) minus 1,536-frame WOLA delay yields 18,944 wet frames.
            h.waitForWetFrames(16_896)
            assertTrue(
                h.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fedFrames + 4_096, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs((fedFrames + 4_096).toLong(), 44_100),
                    1,
                ),
            )
            val resumedChunks = h.inner.writtenChunks.subList(chunksBeforeResume, h.inner.writtenChunks.size)
            assertTrue("Expected resumed chunks after W", resumedChunks.isNotEmpty())
            assertEquals(
                "First resumed chunk must start at exact PTS of W",
                SourceSeparationAudioSink.framesToDurationUs(wBeforePause.toLong(), 44_100),
                resumedChunks.first().first,
            )
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun pausedBlendCommitBeforeFirstPlayAndDragBackCancellation() {
        val h = Harness(vocalScale = 0.25f, pausedEligible = true)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 40_960)
            val rendererListener = object : AudioSink.Listener {
                override fun onPositionDiscontinuity() = Unit
                override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) = Unit
                override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) = Unit
            }
            h.sink.setListener(rendererListener)
            h.sink.configure(pcmConfig("paused-before-play"))
            assertTrue(h.sink.handleBuffer(slicePcm16Buffer(allPcm, 0, 2_048), 0L, 1))
            h.sink.pause()

            h.trackBridge.onRefillTriggered = {
                h.sink.flush()
                h.sink.flush()
                h.sink.flush()
            }
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            assertEquals(1, h.trackBridge.refillTriggers)

            // Complete paused zero-offset refill at blend=0.0 while AudioTrack has NEVER played
            // (inner.currentPositionUs remains CURRENT_POSITION_NOT_SET).
            var fed = 0
            for (block in 0 until 7) {
                val buf = slicePcm16Buffer(allPcm, fed, 4_096)
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100)
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
                while (!h.sink.handleBuffer(buf, ptsUs, 1)) {
                    assertTrue(System.nanoTime() < deadline)
                    Thread.sleep(5)
                }
                fed += 4_096
            }
            h.waitForWetFrames(23_000)
            assertTrue(
                h.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            val refilledFrames = (h.inner.writtenBytesTotal / 4L).toInt()
            val refilledMeanAbs = meanAbsPcm16(concatChunksBytes(h.inner.writtenChunks))

            // Commit 1.0 then drag back and commit 0.0 -> must cancel pending remix (zero flush on play!).
            val flushesBefore = h.inner.flushCount
            h.sink.setUserBlend(1.0f, isCommit = true)
            h.sink.setUserBlend(0.0f, isCommit = true)
            h.sink.play()
            assertEquals("Drag-back to original blend must cancel redundant flush", flushesBefore, h.inner.flushCount)
            h.sink.pause()

            // Fresh paused refill, then commit 1.0 while !playedSinceInnerReset -> play() remixes full [0, W)!
            h.sink.forceDisableImmediately()
            h.sink.flush()
            h.inner.writtenChunks.clear()
            assertTrue(h.sink.handleBuffer(slicePcm16Buffer(allPcm, 0, 2_048), 0L, 1))
            h.sink.pause()
            h.lastReadyLatch = CountDownLatch(1)
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()

            fed = 0
            for (block in 0 until 7) {
                val buf = slicePcm16Buffer(allPcm, fed, 4_096)
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100)
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
                while (!h.sink.handleBuffer(buf, ptsUs, 1)) {
                    assertTrue(System.nanoTime() < deadline)
                    Thread.sleep(5)
                }
                fed += 4_096
            }
            h.waitForWetFrames(23_000)
            assertTrue(
                h.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            val refilledFrames2 = (h.inner.writtenBytesTotal / 4L).toInt()
            assertEquals(AudioSink.CURRENT_POSITION_NOT_SET, h.inner.currentPositionUs)

            val flushesBeforeRemix = h.inner.flushCount
            val chunksBeforeRemix = h.inner.writtenChunks.size
            h.sink.setUserBlend(1.0f, isCommit = true)
            h.sink.play()

            assertEquals(flushesBeforeRemix + 1, h.inner.flushCount)
            val remixedChunks = h.inner.writtenChunks.subList(chunksBeforeRemix, h.inner.writtenChunks.size)
            assertEquals(0L, remixedChunks.first().first)
            val remixedBytes = concatChunksBytes(remixedChunks)
            assertEquals(refilledFrames2 * 4, remixedBytes.size)
            assertTrue(meanAbsPcm16(remixedBytes) > refilledMeanAbs * 2.2)
            assertTrue(refilledFrames > 0)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun pausedManualDisableReplaysBitExactDryPreservingHotGraceAndPausedReenableRemixesInMemory() {
        val h = Harness(vocalScale = 0.25f, pausedEligible = true)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            h.sink.configure(pcmConfig("paused-disable-grace"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            var fed = 0
            repeat(4) {
                assertTrue(
                    h.sink.handleBuffer(
                        slicePcm16Buffer(allPcm, fed, 4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                        1,
                    ),
                )
                fed += 4_096
                h.waitForWetFrames(maxOf(512, fed - 3_584))
            }
            assertTrue(
                h.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            val w = (h.inner.writtenBytesTotal / 4L).toInt()
            val wet0MeanAbs = meanAbsPcm16(concatChunksBytes(h.inner.writtenChunks))

            val session = h.runtimeProvider.createdSessions.single()
            val resetsBefore = session.resetCount.get()
            val flushesBefore = h.inner.flushCount

            // Pause at F_play = 4,096 and manually disable separation.
            val fPlay1 = 4_096
            h.sink.pause()
            h.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(fPlay1.toLong(), 44_100)
            h.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            assertEquals(SeparationSessionPhase.GRACE_UNITY, h.sink.currentPhase)
            assertTrue(h.sink.isAudioOffloadBlocked)
            assertEquals(flushesBefore, h.inner.flushCount)

            val chunksBeforeDryReplay = h.inner.writtenChunks.size
            h.sink.play()

            // Verify single inner-only flush, bit-exact dry PCM [F_play, W), hot GRACE_UNITY & zero cache reset!
            assertEquals(flushesBefore + 1, h.inner.flushCount)
            assertEquals(0, h.trackBridge.refillTriggers)
            assertEquals(SourceSeparationAudioSink.SinkState.GRACE_UNITY, h.sink.currentState)
            assertTrue("Hot 15 s grace must stay active after paused manual disable", h.sink.isAudioOffloadBlocked)
            assertFalse("Inference session must stay hot during GRACE_UNITY", session.closed.get())
            assertEquals(resetsBefore, session.resetCount.get())

            val dryReplayedBytes = concatChunksBytes(
                h.inner.writtenChunks.subList(chunksBeforeDryReplay, h.inner.writtenChunks.size),
            )
            val expectedDryBytes = allPcm.copyOfRange(fPlay1 * 4, w * 4)
            assertArrayEquals("Paused manual disable must replay bit-exact original dry PCM", expectedDryBytes, dryReplayedBytes)

            // Pause again inside hot 15 s GRACE_UNITY at F_play = 6,144 and re-enable at blend = 1.0!
            val fPlay2 = 6_144
            h.sink.pause()
            h.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(fPlay2.toLong(), 44_100)
            h.sink.setSeparationEnabled(enabled = true, blend = 1.0f)
            assertEquals("Paused re-enable inside hot GRACE_UNITY must NOT trigger TrackSelector refill", 0, h.trackBridge.refillTriggers)

            val chunksBeforeReenable = h.inner.writtenChunks.size
            h.sink.play()

            assertEquals(flushesBefore + 2, h.inner.flushCount)
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            assertEquals(resetsBefore, session.resetCount.get())
            val reenabledChunks = h.inner.writtenChunks.subList(chunksBeforeReenable, h.inner.writtenChunks.size)
            assertEquals(SourceSeparationAudioSink.framesToDurationUs(fPlay2.toLong(), 44_100), reenabledChunks.first().first)
            val reenabledBytes = concatChunksBytes(reenabledChunks)
            assertEquals((w - fPlay2) * 4, reenabledBytes.size)
            assertTrue(meanAbsPcm16(reenabledBytes) > wet0MeanAbs * 2.2)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun pausedForceDisableAndGraceExpiredReplayBitExactDryBeforeBypass() {
        // Sub-case A: forceDisableImmediately() while paused in RUN_WET replays bit-exact dry PCM.
        val h1 = Harness(vocalScale = 0.25f, pausedEligible = true)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            h1.sink.configure(pcmConfig("paused-force-disable"))
            h1.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h1.waitForSessionReady()
            h1.sink.play()
            h1.sink.flush()

            var fed = 0
            repeat(4) {
                assertTrue(
                    h1.sink.handleBuffer(
                        slicePcm16Buffer(allPcm, fed, 4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                        1,
                    ),
                )
                fed += 4_096
                h1.waitForWetFrames(maxOf(512, fed - 3_584))
            }
            assertTrue(
                h1.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            val w = (h1.inner.writtenBytesTotal / 4L).toInt()
            val flushesBefore = h1.inner.flushCount

            val fPlay = 4_096
            h1.sink.pause()
            h1.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(fPlay.toLong(), 44_100)
            h1.sink.forceDisableImmediately()
            assertEquals(SeparationSessionPhase.IDLE, h1.sink.currentPhase)
            assertFalse(h1.sink.isAudioOffloadBlocked)

            val chunksBeforePlay = h1.inner.writtenChunks.size
            h1.sink.play()

            assertEquals(flushesBefore + 1, h1.inner.flushCount)
            val dryReplayedBytes = concatChunksBytes(
                h1.inner.writtenChunks.subList(chunksBeforePlay, h1.inner.writtenChunks.size),
            )
            assertArrayEquals(allPcm.copyOfRange(fPlay * 4, w * 4), dryReplayedBytes)
            assertTrue(
                "State must be BYPASS or DRAIN_TO_BYPASS after force disable",
                h1.sink.currentState == SourceSeparationAudioSink.SinkState.BYPASS ||
                    h1.sink.currentState == SourceSeparationAudioSink.SinkState.DRAIN_TO_BYPASS,
            )

            // Drain any remaining lead frames so sink finishes in BYPASS.
            assertTrue(
                h1.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed + 1_024, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs((fed + 1_024).toLong(), 44_100),
                    1,
                ),
            )
            assertEquals(SourceSeparationAudioSink.SinkState.BYPASS, h1.sink.currentState)
        } finally {
            h1.shutdown()
        }

        // Sub-case B: ManualDisable followed by 15 s grace expiry while paused replays bit-exact dry PCM.
        val h2 = Harness(vocalScale = 0.25f, pausedEligible = true)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            h2.sink.configure(pcmConfig("paused-grace-expired"))
            h2.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h2.waitForSessionReady()
            h2.sink.play()
            h2.sink.flush()

            var fed = 0
            repeat(4) {
                assertTrue(
                    h2.sink.handleBuffer(
                        slicePcm16Buffer(allPcm, fed, 4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                        1,
                    ),
                )
                fed += 4_096
                h2.waitForWetFrames(maxOf(512, fed - 3_584))
            }
            assertTrue(
                h2.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            val w = (h2.inner.writtenBytesTotal / 4L).toInt()
            val flushesBefore = h2.inner.flushCount

            val fPlay = 4_096
            h2.sink.pause()
            h2.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(fPlay.toLong(), 44_100)
            h2.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            h2.graceScheduler.fire()
            assertEquals(SeparationSessionPhase.IDLE, h2.sink.currentPhase)
            assertFalse(h2.sink.isAudioOffloadBlocked)

            val chunksBeforePlay = h2.inner.writtenChunks.size
            h2.sink.play()

            assertEquals(flushesBefore + 1, h2.inner.flushCount)
            val dryReplayedBytes = concatChunksBytes(
                h2.inner.writtenChunks.subList(chunksBeforePlay, h2.inner.writtenChunks.size),
            )
            assertArrayEquals(allPcm.copyOfRange(fPlay * 4, w * 4), dryReplayedBytes)
            assertTrue(
                h2.sink.currentState == SourceSeparationAudioSink.SinkState.BYPASS ||
                    h2.sink.currentState == SourceSeparationAudioSink.SinkState.DRAIN_TO_BYPASS,
            )
        } finally {
            h2.shutdown()
        }
    }

    @Test
    fun pausedInnerRemixGuardsEncoderDelayGaplessBoundarySkipSilenceAndBackpressure() {
        // Sub-case A: encoderDelay > 0 prepends exact zero-PCM trim prefix at ptsUs(F_play).
        val hTrim = Harness(vocalScale = 0.25f)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            hTrim.sink.configure(pcmConfig("encoder-delay-track", encoderDelay = 512))
            hTrim.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            hTrim.waitForSessionReady()
            hTrim.sink.play()
            hTrim.sink.flush()

            var fed = 0
            repeat(4) {
                assertTrue(
                    hTrim.sink.handleBuffer(
                        slicePcm16Buffer(allPcm, fed, 4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                        1,
                    ),
                )
                fed += 4_096
                hTrim.waitForWetFrames(maxOf(512, fed - 3_584))
            }
            assertTrue(
                hTrim.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            val w = (hTrim.inner.writtenBytesTotal / 4L).toInt()
            val fPlay = 4_096
            val fPlayPtsUs = SourceSeparationAudioSink.framesToDurationUs(fPlay.toLong(), 44_100)

            hTrim.sink.pause()
            hTrim.inner.currentPositionUs = fPlayPtsUs
            hTrim.sink.setUserBlend(1.0f, isCommit = true)

            val chunksBeforePlay = hTrim.inner.writtenChunks.size
            hTrim.sink.play()

            val postFlushChunks = hTrim.inner.writtenChunks.subList(chunksBeforePlay, hTrim.inner.writtenChunks.size)
            assertTrue(postFlushChunks.size >= 2)
            assertEquals("Trim prefix must carry ptsUs(F_play)", fPlayPtsUs, postFlushChunks[0].first)
            assertEquals("Trim prefix must match exact encoderDelay bytes", 512 * 4, postFlushChunks[0].second.size)
            assertArrayEquals(ByteArray(512 * 4), postFlushChunks[0].second)
            assertEquals("First audio chunk after trim prefix must also carry ptsUs(F_play)", fPlayPtsUs, postFlushChunks[1].first)
            val audioBytes = concatChunksBytes(postFlushChunks.drop(1))
            assertEquals((w - fPlay) * 4, audioBytes.size)
        } finally {
            hTrim.shutdown()
        }

        // Sub-case B: skipSilenceEnabled skips paused inner remix safely without flushing.
        val hSkip = Harness(vocalScale = 0.25f)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            hSkip.sink.configure(pcmConfig("skip-silence-track"))
            hSkip.sink.setSkipSilenceEnabled(true)
            hSkip.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            hSkip.waitForSessionReady()
            hSkip.sink.play()
            hSkip.sink.flush()

            var fed = 0
            repeat(4) {
                assertTrue(
                    hSkip.sink.handleBuffer(
                        slicePcm16Buffer(allPcm, fed, 4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                        1,
                    ),
                )
                fed += 4_096
                hSkip.waitForWetFrames(maxOf(512, fed - 3_584))
            }
            assertTrue(
                hSkip.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            val flushesBefore = hSkip.inner.flushCount
            hSkip.sink.pause()
            hSkip.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(4_096L, 44_100)
            hSkip.sink.setUserBlend(1.0f, isCommit = true)
            hSkip.sink.play()
            assertEquals("SkipSilence guard must prevent paused inner flush", flushesBefore, hSkip.inner.flushCount)
        } finally {
            hSkip.shutdown()
        }

        // Sub-case C: inner backpressure mid-remix preserves exact ByteBuffer reference and finishes [F_play, W).
        val hBp = Harness(vocalScale = 0.25f)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 28_672)
            hBp.sink.configure(pcmConfig("backpressure-remix"))
            hBp.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            hBp.waitForSessionReady()
            hBp.sink.play()
            hBp.sink.flush()

            var fed = 0
            repeat(4) {
                assertTrue(
                    hBp.sink.handleBuffer(
                        slicePcm16Buffer(allPcm, fed, 4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                        1,
                    ),
                )
                fed += 4_096
                hBp.waitForWetFrames(maxOf(512, fed - 3_584))
            }
            assertTrue(
                hBp.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            fed += 1_024
            val w = (hBp.inner.writtenBytesTotal / 4L).toInt()
            val fPlay = 2_048

            hBp.sink.pause()
            hBp.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(fPlay.toLong(), 44_100)
            hBp.sink.setUserBlend(1.0f, isCommit = true)

            // Reject the very first remixed chunk during play(); FakeInnerAudioSink enforces `===` reference identity.
            hBp.inner.rejectNextHandleBufferCount = 1
            val chunksBeforePlay = hBp.inner.writtenChunks.size
            hBp.sink.play()

            assertNotNull("First rejected remix buffer must be retained", hBp.inner.lastRejectedBufferRef)
            assertTrue("hasPendingData must remain true while remix is pending", hBp.sink.hasPendingData())

            // Next handleBuffer retries exact same ByteBuffer, completes remaining [F_play, W), then writes W+.
            assertTrue(
                hBp.sink.handleBuffer(
                    slicePcm16Buffer(allPcm, fed, 1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fed.toLong(), 44_100),
                    1,
                ),
            )
            assertEquals(null, hBp.inner.lastRejectedBufferRef)
            val allPostFlushChunks = hBp.inner.writtenChunks.subList(chunksBeforePlay, hBp.inner.writtenChunks.size)
            assertEquals(
                SourceSeparationAudioSink.framesToDurationUs(fPlay.toLong(), 44_100),
                allPostFlushChunks.first().first,
            )
            val totalWrittenFramesAfterFlush = allPostFlushChunks.sumOf { it.second.size } / 4
            assertTrue(
                "Must write at least full [F_play, W) = ${w - fPlay} frames, got $totalWrittenFramesAfterFlush",
                totalWrittenFramesAfterFlush >= (w - fPlay),
            )
        } finally {
            hBp.shutdown()
        }

        // Sub-case D: gapless boundary guard skips remix when hardware is still prior to the dispatched boundary.
        val hGap = Harness(vocalScale = 0.25f)
        try {
            val allPcm = makeSinePcm16Bytes(totalFrames = 24_576)
            hGap.sink.configure(pcmConfig("gap-A"))
            hGap.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            hGap.waitForSessionReady()
            hGap.sink.play()
            hGap.sink.flush()

            assertTrue(hGap.sink.handleBuffer(slicePcm16Buffer(allPcm, 0, 4_096), 0L, 1))
            hGap.waitForWetFrames(512)

            // Queue same-format gapless transition to Track B at PTS 10,000,000 us.
            hGap.sink.setOutputStreamOffsetUs(10_000_000L)
            hGap.sink.handleDiscontinuity()
            hGap.sink.configure(pcmConfig("gap-B"))

            assertTrue(hGap.sink.handleBuffer(slicePcm16Buffer(allPcm, 4_096, 4_096), 10_000_000L, 1))
            hGap.waitForWetFrames(4_608)
            assertTrue(hGap.sink.handleBuffer(slicePcm16Buffer(allPcm, 8_192, 4_096), 10_092_879L, 1))
            hGap.waitForWetFrames(8_704)
            assertTrue(hGap.sink.handleBuffer(slicePcm16Buffer(allPcm, 12_288, 1_024), 10_185_758L, 1))

            val flushesBefore = hGap.inner.flushCount
            hGap.sink.pause()
            // Hardware is still playing Track A (< 10,000,000 us anchor of Track B).
            hGap.inner.currentPositionUs = 50_000L
            hGap.sink.setUserBlend(1.0f, isCommit = true)
            hGap.sink.play()
            assertEquals("Gapless guard must skip flush when hardware precedes dispatched boundary", flushesBefore, hGap.inner.flushCount)
        } finally {
            hGap.shutdown()
        }
    }

    @Test
    fun pauseResumeWithoutFlushBypassesThrottleUntilInnerAdvancesAndResetsTierOnFormatChange() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("resume-track", sampleRateHz = 44_100, channelCount = 2))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.25f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            var fedFrames = 0L
            fun feedAndWaitBlock() {
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100)
                assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), ptsUs, 1))
                fedFrames += 4_096L
                val completeBlocks = (fedFrames / 4_096L).toInt()
                h.waitForWetFrames(completeBlocks * 4_096 - 3_584)
            }

            // Enter RUN_WET and feed enough audio (> 1.0 s replay tail) to simulate a large queued buffer.
            repeat(18) { feedAndWaitBlock() }
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Lock calibrator with full-buffer rejections spanning >= 600 ms.
            // Loop until calibrated because a fast worker can drain its block in pass 2 of the
            // previous handleBuffer(), leaving a single iteration with no pending write to reject.
            var calibrationAttempts = 0
            while (!h.calibrator.isCalibrated && calibrationAttempts < 12) {
                calibrationAttempts++
                h.clockMs.addAndGet(200L)
                val writtenFrames = h.inner.writtenBytesTotal / 4L
                val writtenEndUs = SourceSeparationAudioSink.framesToDurationUs(writtenFrames, 44_100)
                h.inner.currentPositionUs = (writtenEndUs - 600_000L).coerceAtLeast(500_000L)
                h.inner.rejectNextHandleBufferCount = 1
                feedAndWaitBlock()
                h.inner.rejectNextHandleBufferCount = 0
            }
            assertTrue(h.calibrator.isCalibrated)
            val lockedDownstreamUs = h.calibrator.calibratedDownstreamWallUs
            assertEquals(40_000L, h.sink.getAudioTrackBufferSizeUs())

            // Pause with inner position > 1.0 s behind writeCursor so paused remix bails out without flushing,
            // then disable separation (GRACE_UNITY) and resume — matching the Android 12+ RESUMING deadlock.
            h.inner.currentPositionUs = 100_000L
            h.sink.pause()
            h.sink.setSeparationEnabled(enabled = false, blend = 0.25f)
            val flushesBefore = h.inner.flushCount
            val bytesBeforeResume = h.inner.writtenBytesTotal
            h.sink.play()
            assertEquals("Paused disable beyond replay tail must skip flush", flushesBefore, h.inner.flushCount)
            assertEquals(
                "Post-resume advance latch must request fast 20 ms wakeup cadence",
                20_000L,
                h.sink.getAudioTrackBufferSizeUs(),
            )

            // Even with inner position frozen far behind writeCursor, writes must bypass throttling.
            feedAndWaitBlock()
            assertEquals(SourceSeparationAudioSink.SinkState.GRACE_UNITY, h.sink.currentState)
            assertTrue(
                "Writes must bypass steady throttling while RESUMING innerPosUs is frozen",
                h.inner.writtenBytesTotal > bytesBeforeResume,
            )

            // A full-buffer rejection while still frozen must not inflate calibratedDownstreamWallUs.
            h.inner.rejectNextHandleBufferCount = 2
            feedAndWaitBlock()
            assertNotNull("Expected inner rejection while frozen to exercise recordInnerBufferFull()", h.inner.lastRejectedBufferRef)
            assertEquals(lockedDownstreamUs, h.calibrator.calibratedDownstreamWallUs)
            h.inner.rejectNextHandleBufferCount = 0

            // Minor jitter (+25 ms < 100 ms) must keep throttling bypassed.
            h.inner.currentPositionUs = 125_000L
            val bytesBeforeJitterWrite = h.inner.writtenBytesTotal
            feedAndWaitBlock()
            assertTrue(h.inner.writtenBytesTotal > bytesBeforeJitterWrite)
            assertEquals(20_000L, h.sink.getAudioTrackBufferSizeUs())

            // Once innerPosUs advances >= 100 ms past the resume anchor, normal throttling resumes.
            h.inner.currentPositionUs = 250_000L
            val bytesAfterResumeConfirmed = h.inner.writtenBytesTotal
            h.sink.handleBuffer(
                makePcm16Buffer(1_024),
                SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                1,
            )
            fedFrames += 1_024L
            assertEquals(
                "Steady-state throttling must resume once innerPosUs has advanced past the margin",
                bytesAfterResumeConfirmed,
                h.inner.writtenBytesTotal,
            )
            assertEquals(40_000L, h.sink.getAudioTrackBufferSizeUs())

            // Escalate tier to UNTHROTTLED on a 48 kHz 5.1 format: same-format configure preserves it,
            // while switching back to 44.1 kHz stereo resets tier and underrun count.
            h.sink.setSeparationEnabled(enabled = true, blend = 0.25f)
            h.sink.flush()
            h.sink.configure(pcmConfig("track-51", sampleRateHz = 48_000, channelCount = 6))
            repeat(3) { h.calibrator.onUnderrun() }
            assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, h.calibrator.throttleTier)

            h.sink.flush()
            h.sink.configure(pcmConfig("track-51-seek", sampleRateHz = 48_000, channelCount = 6))
            assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, h.calibrator.throttleTier)

            h.sink.flush()
            h.sink.configure(pcmConfig("track-stereo", sampleRateHz = 44_100, channelCount = 2))
            assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, h.calibrator.throttleTier)
            assertEquals(0, h.calibrator.underrunCount)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun idleBypassDisableAndPauseAfterGraceExpiryPublishOffloadLockRelease() {
        // Sub-case A: idle BYPASS sink (e.g. standby secondary deck) that never receives handleBuffer().
        val hIdle = Harness()
        try {
            hIdle.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            assertEquals(
                SeparationSessionPhase.IDLE to true,
                hIdle.phaseAndBlockHistory.lastOrNull(),
            )
            hIdle.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            assertEquals(
                "Disabling an idle BYPASS sink must publish isAudioOffloadBlocked=false immediately",
                SeparationSessionPhase.IDLE to false,
                hIdle.phaseAndBlockHistory.lastOrNull(),
            )
            assertFalse(hIdle.sink.isAudioOffloadBlocked)
        } finally {
            hIdle.shutdown()
        }

        // Sub-case B: grace timer expires while isPlaying=true, then pause() runs before handleBuffer().
        val hRace = Harness()
        try {
            hRace.sink.configure(pcmConfig("pause-race"))
            hRace.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            hRace.waitForSessionReady()
            hRace.sink.play()
            hRace.sink.flush()

            assertTrue(hRace.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            hRace.waitForWetFrames(512)
            assertTrue(hRace.sink.handleBuffer(makePcm16Buffer(2_048), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, hRace.sink.currentState)

            // Disable while playing, enter GRACE_UNITY, then expire grace without another handleBuffer().
            hRace.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            assertTrue(hRace.sink.handleBuffer(makePcm16Buffer(4_096), 139_318L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.GRACE_UNITY, hRace.sink.currentState)
            assertEquals(SeparationSessionPhase.GRACE_UNITY to true, hRace.phaseAndBlockHistory.lastOrNull())

            hRace.graceScheduler.fire()
            // Still playing and no handleBuffer() yet; pausing before the next tick must publish release.
            hRace.sink.pause()
            assertEquals(
                "pause() must publish queued GraceExpired release so offload lock cannot strand",
                SeparationSessionPhase.IDLE to false,
                hRace.phaseAndBlockHistory.lastOrNull(),
            )
            assertFalse(hRace.sink.isAudioOffloadBlocked)
        } finally {
            hRace.shutdown()
        }
    }

    @Test
    fun suppressedWetStarvationFallsBackToDryWithoutDisablingAndResumesWet() {
        val stallNextRun = java.util.concurrent.atomic.AtomicBoolean(false)
        val releaseWorker = CountDownLatch(1)
        val h = Harness(
            sessionRunHook = {
                if (stallNextRun.get()) {
                    releaseWorker.await(3, TimeUnit.SECONDS)
                }
            },
            overloadSuppressed = true,
        )
        try {
            h.sink.configure(pcmConfig("overlap-dry-fallback"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Enter steady-state RUN_WET with initial wet frames.
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            h.waitForWetFrames(512)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(2_048), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Stall the worker and push extra input so availWet drops to 0 with abundant dry lead.
            stallNextRun.set(true)
            var pts = 139_318L
            repeat(3) {
                assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), pts, 1))
                pts += 92_880L
            }
            val bytesBeforeFallback = h.inner.writtenBytesTotal

            // First starvation observation arms the wait timer; past 100 ms must drop to PRIME_DRY
            // and emit dry PCM without disabling separation or releasing the inference session.
            h.clockMs.addAndGet(150L)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), pts, 1))
            pts += 92_880L
            assertEquals(SourceSeparationAudioSink.SinkState.PRIME_DRY, h.sink.currentState)
            assertTrue("PRIME_DRY fallback must write dry PCM instead of stalling AudioTrack", h.inner.writtenBytesTotal > bytesBeforeFallback)
            assertTrue("Overlap contention callback must fire", h.overlapContentionCount.get() >= 1)
            assertTrue("Suppressed starvation must not trigger OverloadAutoDisabled", h.overloadEvents.isEmpty())
            assertTrue("Sink must remain armed during temporary dry fallback", h.sink.isAudioOffloadBlocked)
            assertTrue("Shared worker session must stay ready during temporary dry fallback", h.executor.isSessionReady)

            // Release the worker: once wet frames overtake writeCursor, sink resumes RUN_WET automatically.
            stallNextRun.set(false)
            releaseWorker.countDown()
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            while (System.nanoTime() < deadline && h.sink.currentState != SourceSeparationAudioSink.SinkState.RUN_WET) {
                h.sink.handleBuffer(makePcm16Buffer(1_024), pts, 1)
                pts += 23_220L
                Thread.sleep(10)
            }
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            assertTrue(h.overloadEvents.isEmpty())
        } finally {
            stallNextRun.set(false)
            releaseWorker.countDown()
            h.shutdown()
        }
    }

    @Test
    fun inputQuiescencePumpsRemainingWetAndTailFramesWithoutPlayToEndOfStream() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("unprepared-next-track"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Feed 5 full 4096-frame blocks plus a 1500-frame partial tail (total 21,980 frames),
            // then stop calling handleBuffer() WITHOUT calling playToEndOfStream() — matching
            // ExoPlayer waiting on an unprepared next MediaPeriod to advance past Track N's end.
            var fedFrames = 0L
            repeat(5) {
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100)
                assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), ptsUs, 1))
                fedFrames += 4_096L
            }
            val tailFrames = 1_500
            assertTrue(
                h.sink.handleBuffer(
                    makePcm16Buffer(tailFrames),
                    SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                    1,
                ),
            )
            fedFrames += tailFrames.toLong()
            h.waitForWetFrames(5 * 4_096 - 3_584)

            // Before quiescence window elapses, WOLA + partial tail frames are still buffered.
            assertTrue(
                "Expected tail frames buffered in dryRing before quiescence drain",
                h.inner.writtenBytesTotal < fedFrames * 4L,
            )

            // Simulate ExoPlayer polling getCurrentPositionUs() without new handleBuffer() calls.
            h.clockMs.addAndGet(50L)
            h.sink.getCurrentPositionUs(sourceEnded = false)
            h.clockMs.addAndGet(100L)
            h.sink.getCurrentPositionUs(sourceEnded = false)

            assertEquals(
                "All buffered frames (including WOLA + sub-block tail) must drain to inner without playToEndOfStream()",
                fedFrames * 4L,
                h.inner.writtenBytesTotal,
            )

            // If upstream later resumes (transient network stall rather than track end), separation
            // must cleanly re-anchor and return to RUN_WET without false overload triggers.
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            while (System.nanoTime() < deadline && h.sink.currentState != SourceSeparationAudioSink.SinkState.RUN_WET) {
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100)
                h.sink.handleBuffer(makePcm16Buffer(4_096), ptsUs, 1)
                fedFrames += 4_096L
                Thread.sleep(10)
            }
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            assertTrue(h.overloadEvents.isEmpty())
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun pausedGraceExpiryWithPendingTailDrainsDryFramesOnPlay() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("paused-grace-tail"))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            // Enter RUN_WET and leave a non-empty tail buffered in dryRing.
            var fedFrames = 0L
            repeat(3) {
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100)
                assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), ptsUs, 1))
                fedFrames += 4_096L
                h.waitForWetFrames((it + 1) * 4_096 - 3_584)
            }
            assertTrue(
                h.sink.handleBuffer(
                    makePcm16Buffer(2_048),
                    SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                    1,
                ),
            )
            fedFrames += 2_048L
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            val writtenBeforePause = h.inner.writtenBytesTotal / 4L
            assertTrue("Expected unwritten tail frames in dryRing before pause", writtenBeforePause < fedFrames)

            // Pause at the played frontier, disable Karaoke, let 15 s grace expire while paused,
            // then resume without any subsequent handleBuffer() calls.
            h.inner.currentPositionUs = SourceSeparationAudioSink.framesToDurationUs(writtenBeforePause, 44_100)
            h.sink.pause()
            h.sink.setSeparationEnabled(enabled = false, blend = 0.0f)
            h.graceScheduler.fire()

            val bytesBeforePlay = h.inner.writtenBytesTotal
            h.sink.play()

            assertEquals(
                "play() must drain remaining DRAIN_TO_BYPASS dryRing tail into inner immediately",
                SourceSeparationAudioSink.SinkState.BYPASS,
                h.sink.currentState,
            )
            assertTrue(
                "Expected trapped tail frames to be written during play()",
                h.inner.writtenBytesTotal > bytesBeforePlay,
            )
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun steadyStateThrottleStallWatchdogBreaksDeadlockWhenInnerPositionFreezes() {
        val h = Harness()
        try {
            h.sink.setListener(
                object : AudioSink.Listener {
                    override fun onPositionDiscontinuity() = Unit
                    override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) = Unit
                    override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) = Unit
                },
            )
            h.sink.configure(pcmConfig("mid-track-stall", sampleRateHz = 44_100, channelCount = 2))
            h.sink.setSeparationEnabled(enabled = true, blend = 0.25f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            var fedFrames = 0L
            fun feedAndWaitBlock() {
                val ptsUs = SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100)
                assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), ptsUs, 1))
                fedFrames += 4_096L
                val completeBlocks = (fedFrames / 4_096L).toInt()
                h.waitForWetFrames(completeBlocks * 4_096 - 3_584)
            }

            repeat(12) { feedAndWaitBlock() }
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Lock steady-state latency calibration.
            var calibrationAttempts = 0
            while (!h.calibrator.isCalibrated && calibrationAttempts < 12) {
                calibrationAttempts++
                h.clockMs.addAndGet(200L)
                val writtenFrames = h.inner.writtenBytesTotal / 4L
                val writtenEndUs = SourceSeparationAudioSink.framesToDurationUs(writtenFrames, 44_100)
                h.inner.currentPositionUs = (writtenEndUs - 600_000L).coerceAtLeast(500_000L)
                h.inner.rejectNextHandleBufferCount = 1
                feedAndWaitBlock()
                h.inner.rejectNextHandleBufferCount = 0
            }
            assertTrue(h.calibrator.isCalibrated)

            // Freeze innerPosUs well behind lastWrittenEndPtsUs so steady-state throttle engages.
            val writtenFramesBeforeStall = h.inner.writtenBytesTotal / 4L
            val writtenEndUsBeforeStall = SourceSeparationAudioSink.framesToDurationUs(writtenFramesBeforeStall, 44_100)
            h.inner.currentPositionUs = writtenEndUsBeforeStall - 400_000L
            val bytesAtStallStart = h.inner.writtenBytesTotal

            // First call within stall window remains throttled.
            h.sink.handleBuffer(
                makePcm16Buffer(1_024),
                SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                1,
            )
            fedFrames += 1_024L
            assertEquals("Initial write should remain throttled", bytesAtStallStart, h.inner.writtenBytesTotal)

            // Once innerPosUs stays frozen >= 300 ms, watchdog must release throttling and write to inner.
            h.clockMs.addAndGet(320L)
            h.sink.handleBuffer(
                makePcm16Buffer(1_024),
                SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                1,
            )
            fedFrames += 1_024L
            assertTrue(
                "Stall watchdog must break steady throttling so AudioTrack can recover",
                h.inner.writtenBytesTotal > bytesAtStallStart,
            )
            assertEquals(
                "Recovery latch should switch wakeup cadence to fast 20 ms until inner advances",
                20_000L,
                h.sink.getAudioTrackBufferSizeUs(),
            )

            // A synchronous onUnderrun() callback right after recovery write must be attributed to
            // throttling so the calibrator bumps its downstream safety floor.
            val underrunsBefore = h.calibrator.underrunCount
            val listener = h.inner.activeListener
            assertNotNull("Expected intercepting AudioSink.Listener to be registered", listener)
            listener!!.onUnderrun(22_050, 500L, 320L)
            assertEquals(underrunsBefore + 1, h.calibrator.underrunCount)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun playToEndOfStreamRetriesForwardingUntilInnerFinishesDraining() {
        val h = Harness()
        try {
            h.sink.configure(pcmConfig("eos-inner-backpressure"))
            h.sink.setSeparationEnabled(enabled = true, blend = 1.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            assertTrue(h.sink.handleBuffer(makePcm16Buffer(4_096), 0L, 1))
            h.waitForWetFrames(512)
            assertTrue(h.sink.handleBuffer(makePcm16Buffer(1_024), 92_879L, 1))
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Simulate DefaultAudioSink.drainToEndOfStream() returning false on the first 3 calls
            // because AudioTrack is full right after pumping the final dryRing tail.
            h.inner.deferPlayToEndOfStreamCount = 3

            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            while (System.nanoTime() < deadline && h.inner.playToEosCount < 1) {
                h.sink.playToEndOfStream()
                Thread.sleep(10)
            }
            assertEquals(1, h.inner.playToEosCount)
            assertFalse("Sink must not report ended while inner has not finished draining", h.sink.isEnded())

            // Two more calls stay deferred; the fourth forwarded call completes inner drain.
            h.sink.playToEndOfStream()
            assertEquals(2, h.inner.playToEosCount)
            assertFalse(h.sink.isEnded())

            h.sink.playToEndOfStream()
            assertEquals(3, h.inner.playToEosCount)
            assertFalse(h.sink.isEnded())

            h.sink.playToEndOfStream()
            assertEquals(4, h.inner.playToEosCount)
            assertTrue("Sink must finish EOS once retried inner.playToEndOfStream() completes", h.sink.isEnded())

            // Once inner reports isEnded()==true, extra polls do not redundantly call inner again.
            repeat(3) { h.sink.playToEndOfStream() }
            assertEquals(4, h.inner.playToEosCount)
        } finally {
            h.shutdown()
        }
    }

    @Test
    fun inputQuiescenceDoesNotFlushTailAsDryAfterPlayToEndOfStreamRequested() {
        val allowDrain = CountDownLatch(1)
        val blockCount = AtomicInteger(0)
        val h = Harness(
            sessionRunHook = {
                // Allow initial 2 blocks to enter RUN_WET, then pause worker during EOS tail drain.
                if (blockCount.incrementAndGet() >= 3) {
                    allowDrain.await(5, TimeUnit.SECONDS)
                }
            },
        )
        try {
            h.sink.configure(pcmConfig("eos-no-dry-quiescence"))
            h.sink.setSeparationEnabled(enabled = true, blend = 1.0f)
            h.waitForSessionReady()
            h.sink.play()
            h.sink.flush()

            var fedFrames = 0L
            repeat(2) {
                assertTrue(
                    h.sink.handleBuffer(
                        makePcm16Buffer(4_096),
                        SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                        1,
                    ),
                )
                fedFrames += 4_096L
                h.waitForWetFrames((it + 1) * 4_096 - 3_584)
            }
            assertTrue(
                h.sink.handleBuffer(
                    makePcm16Buffer(1_024),
                    SourceSeparationAudioSink.framesToDurationUs(fedFrames, 44_100),
                    1,
                ),
            )
            fedFrames += 1_024L
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)

            // Request real EOS while the worker is still finishing the trailing partial block.
            h.sink.playToEndOfStream()
            val bytesAtEosStart = h.inner.writtenBytesTotal

            // Advance past the 120 ms quiescence threshold (still well below 2000 ms EOS timeout).
            h.clockMs.addAndGet(200L)
            h.sink.getCurrentPositionUs(/* sourceEnded = */ false)
            assertEquals(
                "Quiescence must not demote RUN_WET to PRIME_DRY while real EOS wet drain is pending",
                SourceSeparationAudioSink.SinkState.RUN_WET,
                h.sink.currentState,
            )
            assertEquals(
                "Quiescence must not flush WOLA tail as dry during real EOS",
                bytesAtEosStart,
                h.inner.writtenBytesTotal,
            )

            // Release worker -> wet EOS completes cleanly in RUN_WET.
            allowDrain.countDown()
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            while (System.nanoTime() < deadline && !h.sink.isEnded()) {
                h.sink.playToEndOfStream()
                Thread.sleep(10)
            }
            assertTrue(h.sink.isEnded())
            assertEquals(SourceSeparationAudioSink.SinkState.RUN_WET, h.sink.currentState)
            assertEquals(fedFrames * 4L, h.inner.writtenBytesTotal)
        } finally {
            allowDrain.countDown()
            h.shutdown()
        }
    }
}
