package io.github.wluhwluh.separation.media3.playback

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.HandlerThread
import android.os.Process
import android.os.StrictMode
import android.os.SystemClock
import android.os.strictmode.Violation
import android.util.Log
import androidx.annotation.OptIn
import androidx.media3.common.AudioAttributes
import androidx.media3.common.C
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.Player
import androidx.media3.common.TrackSelectionParameters.AudioOffloadPreferences
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.DefaultRenderersFactory
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.audio.DefaultAudioSink
import androidx.media3.exoplayer.audio.ForwardingAudioSink
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.wluhwluh.separation.core.model.CausalBand5ModelContract
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferFailureReason
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.repository.RealSourceSeparationModelRepository
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.NativeCpuRuntimeProvider
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.Media3SourceSeparation
import io.github.wluhwluh.separation.media3.Media3SourceSeparationConfig
import io.github.wluhwluh.separation.media3.model.SeparationPlaybackEvent
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SeparationUnsupportedReason
import io.github.wluhwluh.separation.media3.model.UnsupportedNoticeTrigger
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Self-contained on-device end-to-end playback separation verification running standard Media3
 * [ExoPlayer] + [DefaultRenderersFactory] (standalone, DI-free),
 * [SeparationTrackSelector], [PlaybackSeparationCoordinator], [SourceSeparationAudioSink],
 * and the real FP16 TFLite model.
 */
@OptIn(UnstableApi::class)
@RunWith(AndroidJUnit4::class)
class PlaybackSeparationDeviceTest {

    private class ObservingInnerSink(
        delegate: AudioSink,
    ) : ForwardingAudioSink(delegate) {
        val hardwareUnderrunCount = AtomicInteger(0)
        val steadyStateUnderrunCount = AtomicInteger(0)
        val flushCount = AtomicInteger(0)
        val writtenBytes = AtomicLong(0L)
        val firstFlushSinceMarkMs = AtomicLong(-1L)
        val configuredEncodings = CopyOnWriteArrayList<Int>()
        val configuredChannels = CopyOnWriteArrayList<Int>()

        @Volatile
        var lastAudioSessionId: Int = C.AUDIO_SESSION_ID_UNSET

        @Volatile
        private var lastAudioTrackInitMs: Long = 0L

        @Volatile
        private var upstreamListener: AudioSink.Listener? = null

        fun markFlushWindow() {
            firstFlushSinceMarkMs.set(-1L)
        }

        fun fireUnarmedCapabilitiesChanged() {
            upstreamListener?.onAudioCapabilitiesChanged()
        }

        override fun setListener(listener: AudioSink.Listener) {
            upstreamListener = listener
            super.setListener(object : AudioSink.Listener {
                override fun onPositionDiscontinuity() {
                    listener.onPositionDiscontinuity()
                }

                override fun onPositionAdvancing(playoutStartSystemTimeMs: Long) {
                    listener.onPositionAdvancing(playoutStartSystemTimeMs)
                }

                override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) {
                    val count = hardwareUnderrunCount.incrementAndGet()
                    val sinceTrackInitMs = SystemClock.elapsedRealtime() - lastAudioTrackInitMs
                    if (lastAudioTrackInitMs == 0L || sinceTrackInitMs > 150L) {
                        steadyStateUnderrunCount.incrementAndGet()
                    }
                    Log.w(
                        TAG,
                        "HARDWARE onUnderrun #$count: bufferSize=$bufferSize bufferSizeMs=$bufferSizeMs " +
                            "elapsed=$elapsedSinceLastFeedMs sinceTrackInitMs=$sinceTrackInitMs",
                    )
                    listener.onUnderrun(bufferSize, bufferSizeMs, elapsedSinceLastFeedMs)
                }

                override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) {
                    listener.onSkipSilenceEnabledChanged(skipSilenceEnabled)
                }

                override fun onOffloadBufferEmptying() {
                    listener.onOffloadBufferEmptying()
                }

                override fun onOffloadBufferFull() {
                    listener.onOffloadBufferFull()
                }

                override fun onAudioSinkError(audioSinkError: Exception) {
                    Log.e(TAG, "AudioSink error", audioSinkError)
                    listener.onAudioSinkError(audioSinkError)
                }

                override fun onAudioCapabilitiesChanged() {
                    listener.onAudioCapabilitiesChanged()
                }

                override fun onAudioTrackInitialized(audioTrackConfig: AudioSink.AudioTrackConfig) {
                    lastAudioTrackInitMs = SystemClock.elapsedRealtime()
                    listener.onAudioTrackInitialized(audioTrackConfig)
                }

                override fun onAudioTrackReleased(audioTrackConfig: AudioSink.AudioTrackConfig) {
                    listener.onAudioTrackReleased(audioTrackConfig)
                }

                override fun onSilenceSkipped() {
                    listener.onSilenceSkipped()
                }

                override fun onAudioSessionIdChanged(audioSessionId: Int) {
                    lastAudioSessionId = audioSessionId
                    listener.onAudioSessionIdChanged(audioSessionId)
                }
            })
        }

        override fun setAudioSessionId(audioSessionId: Int) {
            lastAudioSessionId = audioSessionId
            super.setAudioSessionId(audioSessionId)
        }

        override fun configure(audioSinkConfig: AudioSink.AudioSinkConfig) {
            configuredEncodings.add(audioSinkConfig.format.pcmEncoding)
            configuredChannels.add(audioSinkConfig.format.channelCount)
            super.configure(audioSinkConfig)
        }

        override fun flush() {
            flushCount.incrementAndGet()
            firstFlushSinceMarkMs.compareAndSet(-1L, SystemClock.elapsedRealtime())
            super.flush()
        }

        override fun handleBuffer(
            buffer: ByteBuffer,
            presentationTimeUs: Long,
            encodedAccessUnitCount: Int,
        ): Boolean {
            val before = buffer.remaining()
            val accepted = super.handleBuffer(buffer, presentationTimeUs, encodedAccessUnitCount)
            val consumed = before - buffer.remaining()
            if (consumed > 0) {
                writtenBytes.addAndGet(consumed.toLong())
            }
            return accepted
        }
    }

    private class ObservingHooksWrapper(
        private val delegate: PlaybackSeparationCoordinator,
    ) : SourceSeparationPlaybackHooks by delegate {
        val observingInnerRef = AtomicReference<ObservingInnerSink?>(null)

        override fun wrapAudioSink(delegate: AudioSink): AudioSink {
            val spy = ObservingInnerSink(delegate)
            observingInnerRef.set(spy)
            return this.delegate.wrapAudioSink(spy)
        }
    }

    private class DevicePlaybackHarness(
        val abi: String,
        val routeSummary: String,
        val coordinator: PlaybackSeparationCoordinator,
        val observingInner: ObservingInnerSink,
        val player: ExoPlayer,
        private val playerThread: HandlerThread,
        private val scope: CoroutineScope,
        private val runtimeProvider: SourceSeparationRuntimeProvider,
        val events: CopyOnWriteArrayList<SeparationPlaybackEvent>,
        val phaseHistory: CopyOnWriteArrayList<SeparationSessionPhase>,
        val mediaItemTransitions: CopyOnWriteArrayList<String>,
        val flushesAtTransition: ConcurrentHashMap<String, Int>,
    ) {
        suspend fun release() {
            scope.cancel()
            withContext(Dispatchers.Main) {
                player.release()
                coordinator.release()
            }
            runtimeProvider.release()
            playerThread.quitSafely()
            playerThread.join(2_000L)
        }
    }

    // -------------------------------------------------------------------------
    // Test 1: Cold/Hot start, rapid seeks, mid-playback ABSORB_LEAD, 1.5x speed
    // -------------------------------------------------------------------------

    @Test
    fun coldAndHotStartSeekAndMidPlaybackEnableZeroUnderrun() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val clipFile = withContext(Dispatchers.IO) {
            ensureSynthesizedPcm16Wav(
                context = context,
                fileName = "stereo_16b_44k_26s.wav",
                sampleRateHz = 44_100,
                channelCount = 2,
                durationSec = 26,
            )
        }
        val h = createHarness(context, enableFloatOutput = false)
        try {
            val mediaItem = MediaItem.fromUri(Uri.fromFile(clipFile))

            // 1. Cold start: enable separation before starting playback (LOADING/PREFILLING -> RUNNING_WET).
            withContext(Dispatchers.Main) {
                h.coordinator.restoreSavedBlend(0.0f)
                h.coordinator.setEnabled(true)
                h.player.setMediaItem(mediaItem)
                h.player.prepare()
                h.player.play()
            }
            val coldStartMs = measureUntilMs("cold start RUNNING_WET", timeoutMs = 8_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            delay(1_200L)

            // 2. Hot rapid continuous seeks (5x) with separation already warm.
            val seekTargetsMs = listOf(5_000L, 12_000L, 2_000L, 16_000L, 8_000L)
            for (targetMs in seekTargetsMs) {
                withContext(Dispatchers.Main) { h.player.seekTo(targetMs) }
                delay(220L)
            }
            awaitCondition("hot post-seek RUNNING_WET", timeoutMs = 4_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            val posAfterSeeks = withContext(Dispatchers.Main) { h.player.currentPosition }
            assertTrue(
                "Position must advance cleanly from last seek 8000 ms, got $posAfterSeeks ms",
                posAfterSeeks in 7_800L..12_500L,
            )

            // 3. 1.5x speed calibrated throttling + live slider sweep (0.0 -> 0.5 -> 1.0).
            withContext(Dispatchers.Main) {
                h.player.playbackParameters = PlaybackParameters(1.5f)
            }
            delay(1_000L)
            withContext(Dispatchers.Main) { h.coordinator.previewBlend(0.5f) }
            delay(600L)
            withContext(Dispatchers.Main) { h.coordinator.commitBlend(1.0f) }
            delay(1_200L)
            withContext(Dispatchers.Main) {
                h.player.playbackParameters = PlaybackParameters(1.0f)
            }

            // 4. Mid-playback enable from BYPASS (ABSORB_LEAD): must NOT flush inner AudioTrack!
            withContext(Dispatchers.Main) {
                h.coordinator.forceDisableNow()
            }
            awaitCondition("force disable reaches IDLE", timeoutMs = 3_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.IDLE
            }
            delay(1_000L)
            val flushesBeforeMidEnable = h.observingInner.flushCount.get()
            withContext(Dispatchers.Main) {
                h.coordinator.setEnabled(true)
            }
            val midEnableMs = measureUntilMs(
                description = "mid-playback ABSORB_LEAD -> RUNNING_WET",
                timeoutMs = 6_000L,
                onTimeoutDetail = {
                    val playerInfo = withContext(Dispatchers.Main) {
                        "pState=${h.player.playbackState} pwr=${h.player.playWhenReady} pos=${h.player.currentPosition} err=${h.player.playerError}"
                    }
                    "snap=${h.coordinator.snapshot.value} tel=${h.coordinator.diagnosticTelemetry()} " +
                        "events=${h.events} flushes=${h.observingInner.flushCount.get()} " +
                        "phases=${h.phaseHistory.takeLast(8)} $playerInfo"
                },
            ) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            delay(1_000L)
            val flushesAfterMidEnable = h.observingInner.flushCount.get()
            assertEquals(
                "Mid-playback enable must absorb lead without flushing inner AudioTrack",
                flushesBeforeMidEnable,
                flushesAfterMidEnable,
            )

            val underruns = h.observingInner.hardwareUnderrunCount.get()
            Log.i(
                TAG,
                "[${h.abi} | ${h.routeSummary}] Test1 PASS: coldMs=$coldStartMs midEnableMs=$midEnableMs " +
                    "posAfterSeeks=${posAfterSeeks}ms underruns=$underruns events=${h.events}",
            )
            assertEquals("Expected zero hardware underruns across 1.0x/1.5x/seeks/mid-enable", 0, underruns)
            assertTrue("Expected zero fault events, got ${h.events}", h.events.isEmpty())
        } finally {
            h.release()
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Paused zero-offset refill (3 flushes, 0 ms drift, no 1000 ms trap)
    // -------------------------------------------------------------------------

    @Test
    fun pausedZeroOffsetRefillAndUnarmedCapabilitiesNoOp() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val clipFile = withContext(Dispatchers.IO) {
            ensureSynthesizedPcm16Wav(
                context = context,
                fileName = "stereo_16b_44k_26s.wav",
                sampleRateHz = 44_100,
                channelCount = 2,
                durationSec = 26,
            )
        }
        val h = createHarness(context, enableFloatOutput = false)
        try {
            withContext(Dispatchers.Main) {
                h.player.setMediaItem(MediaItem.fromUri(Uri.fromFile(clipFile)))
                h.player.prepare()
                h.player.play()
            }
            delay(1_500L)

            // Pause while playing dry audio in BYPASS.
            withContext(Dispatchers.Main) { h.player.pause() }
            delay(350L)
            awaitCondition("paused refill eligibility must be true", timeoutMs = 2_000L) {
                h.coordinator.isPausedRefillEligibleSnapshot()
            }

            // 1. Unarmed real onAudioCapabilitiesChanged must produce ZERO flushes.
            val flushesBeforeUnarmed = h.observingInner.flushCount.get()
            h.observingInner.fireUnarmedCapabilitiesChanged()
            delay(350L)
            assertEquals(
                "Unarmed capabilities event must not flush AudioSink",
                flushesBeforeUnarmed,
                h.observingInner.flushCount.get(),
            )

            // 2. Armed paused enable -> 3 consecutive flushes, drift == 0 ms, continuous audioSessionId, fast refill.
            val posBefore = withContext(Dispatchers.Main) { h.player.currentPosition }
            val sessionBefore = h.observingInner.lastAudioSessionId
            val flushesBeforeRefill = h.observingInner.flushCount.get()
            h.observingInner.markFlushWindow()
            val underrunsBeforeRefill = h.observingInner.hardwareUnderrunCount.get()

            withContext(Dispatchers.Main) {
                h.coordinator.restoreSavedBlend(0.0f)
                h.coordinator.setEnabled(true)
            }
            awaitCondition("paused zero-offset refill reaches RUNNING_WET", timeoutMs = 8_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            val refillDoneMs = SystemClock.elapsedRealtime()
            val firstFlushMs = h.observingInner.firstFlushSinceMarkMs.get()
            val refillElapsedMs = if (firstFlushMs > 0L) (refillDoneMs - firstFlushMs) else -1L

            // Confirm Media3 also returns cleanly to STATE_READY after hasPendingData() releases.
            awaitCondition("player returns to STATE_READY after paused wet refill", timeoutMs = 2_000L) {
                withContext(Dispatchers.Main) { h.player.playbackState == Player.STATE_READY }
            }
            val posAfter = withContext(Dispatchers.Main) { h.player.currentPosition }
            val sessionAfter = h.observingInner.lastAudioSessionId
            val flushesDelta = h.observingInner.flushCount.get() - flushesBeforeRefill
            val driftMs = abs(posAfter - posBefore)

            // 3. Resume playback immediately from refilled wet buffer -> zero underruns.
            withContext(Dispatchers.Main) { h.player.play() }
            delay(1_500L)
            val underruns = h.observingInner.hardwareUnderrunCount.get() - underrunsBeforeRefill

            Log.i(
                TAG,
                "[${h.abi} | ${h.routeSummary}] Test2 PASS: flushesDelta=$flushesDelta pos=${posBefore}->${posAfter}ms " +
                    "drift=${driftMs}ms session=${sessionBefore}->${sessionAfter} refillMs=$refillElapsedMs underruns=$underruns",
            )
            assertEquals("Single paused zero-offset refill fires 3 consecutive flushes", 3, flushesDelta)
            assertEquals("Paused zero-offset refill must have 0 ms position drift", 0L, driftMs)
            assertEquals("audioSessionId must stay continuous across paused refill", sessionBefore, sessionAfter)
            assertTrue(
                "Paused wet refill took ${refillElapsedMs}ms (must stay well below 1000 ms sleep trap)",
                refillElapsedMs in 0L..750L,
            )
            assertEquals("Zero hardware underruns on paused refill + resume", 0, underruns)
        } finally {
            h.release()
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: Manual disable 15 s GRACE_UNITY rapid toggle + real 15 s release
    // -------------------------------------------------------------------------

    @Test
    fun graceUnityRapidToggleAndReal15sExpiryReleasesOffload() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val clipFile = withContext(Dispatchers.IO) {
            ensureSynthesizedPcm16Wav(
                context = context,
                fileName = "stereo_16b_44k_26s.wav",
                sampleRateHz = 44_100,
                channelCount = 2,
                durationSec = 26,
            )
        }
        val h = createHarness(context, enableFloatOutput = false)
        try {
            withContext(Dispatchers.Main) {
                h.player.repeatMode = Player.REPEAT_MODE_ONE
                h.coordinator.restoreSavedBlend(0.0f)
                h.coordinator.setEnabled(true)
                h.player.setMediaItem(MediaItem.fromUri(Uri.fromFile(clipFile)))
                h.player.prepare()
                h.player.play()
            }
            awaitCondition("initial RUNNING_WET", timeoutMs = 8_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            delay(800L)

            // 1. Rapid A/B toggling within the 15 s grace window stays hot and responsive.
            repeat(3) {
                withContext(Dispatchers.Main) { h.coordinator.setEnabled(false) }
                awaitCondition("enter GRACE_UNITY", timeoutMs = 2_000L) {
                    h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.GRACE_UNITY
                }
                assertFalse(h.coordinator.snapshot.value.userEnabled)
                assertTrue("Offload stays blocked during GRACE_UNITY", h.coordinator.isAudioOffloadBlocked.value)
                delay(350L)

                withContext(Dispatchers.Main) { h.coordinator.setEnabled(true) }
                awaitCondition("instant reopen from GRACE_UNITY", timeoutMs = 1_000L) {
                    h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
                }
                assertTrue(h.coordinator.snapshot.value.userEnabled)
                delay(350L)
            }

            // 2. Disable and wait for the real 15 s grace timer to expire naturally.
            val disableElapsedMs = SystemClock.elapsedRealtime()
            withContext(Dispatchers.Main) { h.coordinator.setEnabled(false) }
            awaitCondition("enter GRACE_UNITY before 15 s expiry", timeoutMs = 2_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.GRACE_UNITY
            }
            // Confirm still in GRACE_UNITY around t = 12 s (did not release early).
            delay(12_000L)
            assertEquals(SeparationSessionPhase.GRACE_UNITY, h.coordinator.snapshot.value.sessionPhase)
            assertTrue(h.coordinator.isAudioOffloadBlocked.value)

            // Wait for 15 s expiry -> transitions seamlessly to IDLE and unblocks AudioOffload.
            awaitCondition("15 s grace expiry releases offload into IDLE", timeoutMs = 6_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.IDLE &&
                    !h.coordinator.isAudioOffloadBlocked.value
            }
            val actualGraceMs = SystemClock.elapsedRealtime() - disableElapsedMs
            delay(600L)

            val underruns = h.observingInner.hardwareUnderrunCount.get()
            Log.i(
                TAG,
                "[${h.abi} | ${h.routeSummary}] Test3 PASS: actualGraceMs=${actualGraceMs}ms underruns=$underruns",
            )
            assertTrue("Expected real grace window ~15 s, got ${actualGraceMs}ms", actualGraceMs in 14_500L..18_000L)
            assertEquals("Zero hardware underruns across rapid toggle and 15 s grace expiry", 0, underruns)
        } finally {
            h.release()
        }
    }

    // -------------------------------------------------------------------------
    // Test 4: Self-contained gapless same-format/cross-rate/Opus-FOA + float PCM
    // -------------------------------------------------------------------------

    @Test
    fun gaplessSameFormatCrossFormatOpusAmbisonicsAndFloatOutput() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val (opusStereoA, opusStereoB, wav44Cross, opusFoaOgg, floatWav) = withContext(Dispatchers.IO) {
            listOf(
                ensureSynthesizedOpusStereoOgg(context, "gap_a_48k_2ch_3s.ogg", durationSec = 3),
                ensureSynthesizedOpusStereoOgg(context, "gap_b_48k_2ch_3s.ogg", durationSec = 3),
                ensureSynthesizedPcm16Wav(context, "gap_cross_44k_2ch_3s.wav", 44_100, 2, 3),
                ensureSynthesizedOpusAmbisonicsOgg(context, "opus_foa_4ch_3s.ogg", durationSec = 3),
                ensureSynthesizedFloat32Wav(context, "stereo_f32_48k_8s.wav", 48_000, 2, 8),
            )
        }

        // Part A: Same-format encoded Opus (mapping_family=0, 0 flush) -> cross-rate 44.1k WAV ->
        // Opus FOA Ambisonics (mapping_family=2) bypass -> auto-recovery to RUNNING_WET.
        val mediaItems = listOf(
            "0_opus_a" to opusStereoA,
            "1_opus_b" to opusStereoB,
            "2_wav_44k" to wav44Cross,
            "3_opus_foa" to opusFoaOgg,
            "4_wav_recover" to wav44Cross,
        ).map { (id, file) ->
            MediaItem.Builder().setMediaId(id).setUri(Uri.fromFile(file)).build()
        }

        val h = createHarness(context, enableFloatOutput = false)
        try {
            withContext(Dispatchers.Main) {
                h.coordinator.restoreSavedBlend(0.25f)
                h.coordinator.setEnabled(true)
                h.player.setMediaItems(mediaItems)
                h.player.prepare()
                h.player.play()
            }
            awaitCondition(
                description = "gapless track 0 RUNNING_WET",
                timeoutMs = 8_000L,
                onTimeoutDetail = {
                    "phase=${h.coordinator.snapshot.value.sessionPhase} " +
                        "events=${h.events} telemetry=${h.coordinator.diagnosticTelemetry()}"
                },
            ) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            val flushesAfterTrack0 = h.observingInner.flushCount.get()

            // Verify same-format encoded gapless transition keeps zero inner flushes.
            awaitCondition("gapless reaches 1_opus_b", timeoutMs = 10_000L) {
                h.mediaItemTransitions.contains("1_opus_b")
            }
            val flushesAtOpusB = checkNotNull(h.flushesAtTransition["1_opus_b"]) {
                "Missing transition flush snapshot for 1_opus_b"
            }
            assertEquals(
                "Same-format gapless Opus->Opus must keep zero inner flushes",
                flushesAfterTrack0,
                flushesAtOpusB,
            )

            // Wait for Opus FOA Ambisonics (3_opus_foa) to enter BYPASS_UNSUPPORTED, then auto-recover on 4_wav_recover.
            var sawOpusBypass = false
            awaitCondition(
                description = "gapless playlist completes through 4_wav_recover",
                timeoutMs = 25_000L,
                onTimeoutDetail = {
                    val pInfo = withContext(Dispatchers.Main) {
                        "state=${h.player.playbackState} idx=${h.player.currentMediaItemIndex} err=${h.player.playerError}"
                    }
                    "transitions=${h.mediaItemTransitions} sawOpusBypass=$sawOpusBypass " +
                        "phase=${h.coordinator.snapshot.value.sessionPhase} events=${h.events} $pInfo"
                },
            ) {
                val snap = h.coordinator.snapshot.value
                if (snap.sessionPhase == SeparationSessionPhase.BYPASS_UNSUPPORTED &&
                    snap.unsupportedReason == SeparationUnsupportedReason.OPUS_AMBISONICS
                ) {
                    sawOpusBypass = true
                }
                h.mediaItemTransitions.contains("4_wav_recover") &&
                    snap.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            delay(600L)

            val opusBypassEvents = h.events
                .filterIsInstance<SeparationPlaybackEvent.UnsupportedTrackBypassed>()
                .filter {
                    it.reason == SeparationUnsupportedReason.OPUS_AMBISONICS &&
                        it.trigger == UnsupportedNoticeTrigger.TRACK_CHANGED_TO_UNSUPPORTED
                }
            val gaplessUnderruns = h.observingInner.hardwareUnderrunCount.get()
            Log.i(
                TAG,
                "[${h.abi} | ${h.routeSummary}] Test4A PASS: transitions=${h.mediaItemTransitions} " +
                    "sawOpusBypass=$sawOpusBypass opusEvents=${opusBypassEvents.size} underruns=$gaplessUnderruns",
            )
            assertTrue("Must detect Opus FOA Ambisonics as BYPASS_UNSUPPORTED", sawOpusBypass || opusBypassEvents.isNotEmpty())
            assertTrue("Must emit TRACK_CHANGED_TO_UNSUPPORTED for Opus FOA", opusBypassEvents.isNotEmpty())
            assertTrue("Switch must stay ON after auto-recovery", h.coordinator.snapshot.value.userEnabled)
            assertEquals("Zero hardware underruns across full gapless playlist", 0, gaplessUnderruns)
        } finally {
            h.release()
        }

        // Part B: audioFloatOutput = true Hi-Res 32-bit float PCM pass through SourceSeparationAudioSink.
        val hFloat = createHarness(context, enableFloatOutput = true)
        try {
            withContext(Dispatchers.Main) {
                hFloat.coordinator.restoreSavedBlend(0.0f)
                hFloat.coordinator.setEnabled(true)
                hFloat.player.setMediaItem(MediaItem.fromUri(Uri.fromFile(floatWav)))
                hFloat.player.prepare()
                hFloat.player.play()
            }
            awaitCondition("audioFloatOutput RUNNING_WET", timeoutMs = 8_000L) {
                hFloat.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET
            }
            delay(2_000L)
            val floatUnderruns = hFloat.observingInner.hardwareUnderrunCount.get()
            Log.i(
                TAG,
                "[${hFloat.abi} | ${hFloat.routeSummary}] Test4B PASS: encodings=${hFloat.observingInner.configuredEncodings} " +
                    "underruns=$floatUnderruns writtenBytes=${hFloat.observingInner.writtenBytes.get()}",
            )
            assertTrue(
                "Expected C.ENCODING_PCM_FLOAT (${C.ENCODING_PCM_FLOAT}) configured on sink, got ${hFloat.observingInner.configuredEncodings}",
                C.ENCODING_PCM_FLOAT in hFloat.observingInner.configuredEncodings,
            )
            assertEquals("Zero hardware underruns with audioFloatOutput=true", 0, floatUnderruns)
        } finally {
            hFloat.release()
        }
    }

    // -------------------------------------------------------------------------
    // Test 5: 7.1 (8ch) live separation or K=5 overload protection + Main-Thread StrictMode
    // -------------------------------------------------------------------------

    @Test
    fun surround71OverloadProtectionAndMainThreadStrictModeZeroViolations() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val wav71 = withContext(Dispatchers.IO) {
            ensureSynthesizedPcm16Wav(
                context = context,
                fileName = "surround71_16b_48k_10s.wav",
                sampleRateHz = 48_000,
                channelCount = 8,
                durationSec = 10,
            )
        }

        // Stage model on IO thread BEFORE arming StrictMode on the Android Main Thread.
        val modelStorageDir = File(context.filesDir, "media3_device_test_models")
        ensureModelReady(context, modelStorageDir)

        val strictExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "StrictMode-Listener").apply { isDaemon = true }
        }
        val separationThreadViolations = CopyOnWriteArrayList<String>()
        val separationVmViolations = CopyOnWriteArrayList<String>()

        var prevThreadPolicy: StrictMode.ThreadPolicy? = null
        var prevVmPolicy: StrictMode.VmPolicy? = null

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            withContext(Dispatchers.Main) {
                prevThreadPolicy = StrictMode.getThreadPolicy()
                prevVmPolicy = StrictMode.getVmPolicy()
                StrictMode.setThreadPolicy(
                    StrictMode.ThreadPolicy.Builder()
                        .detectDiskReads()
                        .detectDiskWrites()
                        .detectNetwork()
                        .penaltyLog()
                        .penaltyListener(strictExecutor) { violation ->
                            recordViolationIfSeparationOwned("THREAD", violation, separationThreadViolations)
                        }
                        .build(),
                )
                StrictMode.setVmPolicy(
                    StrictMode.VmPolicy.Builder()
                        .detectLeakedClosableObjects()
                        .penaltyLog()
                        .penaltyListener(strictExecutor) { violation ->
                            recordViolationIfSeparationOwned("VM", violation, separationVmViolations)
                        }
                        .build(),
                )
            }
        }

        // Verify cold-start Media3SourceSeparation.create(...) itself is main-thread StrictMode-clean.
        val strictFacade = withContext(Dispatchers.Main) {
            Media3SourceSeparation.create(
                context = context,
                config = Media3SourceSeparationConfig(
                    pinnedModelSpec = testPinnedSpec(),
                    modelStorageDir = modelStorageDir,
                ),
            )
        }

        val h = createHarness(context, enableFloatOutput = false, skipSetupIo = true)
        try {
            withContext(Dispatchers.Main) {
                h.coordinator.restoreSavedBlend(0.0f)
                h.coordinator.setEnabled(true)
                h.player.setMediaItem(MediaItem.fromUri(Uri.fromFile(wav71)))
                h.player.prepare()
                h.player.play()
            }

            awaitCondition("7.1 enters RUNNING_WET or triggers OverloadAutoDisabled", timeoutMs = 12_000L) {
                h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET ||
                    h.events.any { it is SeparationPlaybackEvent.OverloadAutoDisabled }
            }

            if (h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.RUNNING_WET &&
                h.events.none { it is SeparationPlaybackEvent.OverloadAutoDisabled }
            ) {
                val observeUntil = SystemClock.elapsedRealtime() + 3_000L
                while (SystemClock.elapsedRealtime() < observeUntil &&
                    h.events.none { it is SeparationPlaybackEvent.OverloadAutoDisabled }
                ) {
                    delay(100L)
                }
            }

            val overloadEvent = h.events.filterIsInstance<SeparationPlaybackEvent.OverloadAutoDisabled>().firstOrNull()
            if (overloadEvent != null) {
                awaitCondition("post-overload cleanly drains to IDLE", timeoutMs = 4_000L) {
                    h.coordinator.snapshot.value.sessionPhase == SeparationSessionPhase.IDLE &&
                        !h.coordinator.snapshot.value.userEnabled &&
                        !h.coordinator.isAudioOffloadBlocked.value
                }
                delay(800L)
                val posStillAdvancing = withContext(Dispatchers.Main) { h.player.currentPosition }
                Log.i(
                    TAG,
                    "[${h.abi} | ${h.routeSummary}] Test5 (7.1 overload auto-disable) PASS: " +
                        "blocks=${overloadEvent.consecutiveOverloadBlocks} " +
                        "lastMs=${"%.2f".format(Locale.US, overloadEvent.lastElapsedMs)} " +
                        "budgetMs=${"%.2f".format(Locale.US, overloadEvent.effectiveBudgetMs)} " +
                        "dryPlaybackPos=${posStillAdvancing}ms",
                )
                assertTrue("Expected consecutiveOverloadBlocks >= 5", overloadEvent.consecutiveOverloadBlocks >= 5)
                assertTrue("Playback must continue seamlessly in dry BYPASS after overload", posStillAdvancing > 500L)
            } else {
                val underruns = h.observingInner.hardwareUnderrunCount.get()
                Log.i(
                    TAG,
                    "[${h.abi} | ${h.routeSummary}] Test5 (7.1 live sustained) PASS: " +
                        "channels=${h.observingInner.configuredChannels} underruns=$underruns events=${h.events}",
                )
                assertEquals("Zero hardware underruns on sustained 7.1 playback", 0, underruns)
                assertTrue("Unexpected fault events on sustained 7.1 playback: ${h.events}", h.events.isEmpty())
            }
        } finally {
            strictFacade.close()
            h.release()
            System.gc()
            delay(250L)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                withContext(Dispatchers.Main) {
                    prevThreadPolicy?.let(StrictMode::setThreadPolicy)
                    prevVmPolicy?.let(StrictMode::setVmPolicy)
                }
            }
            strictExecutor.shutdownNow()
        }

        assertTrue(
            "Separation code caused main-thread StrictMode violations: $separationThreadViolations",
            separationThreadViolations.isEmpty(),
        )
        assertTrue(
            "Separation code leaked closeable objects under StrictMode: $separationVmViolations",
            separationVmViolations.isEmpty(),
        )
    }

    // -------------------------------------------------------------------------
    // Test 6: Null pinnedModelSpec rejects official download & allows local import
    // -------------------------------------------------------------------------

    @Test
    fun nullPinnedSpecRejectsOfficialDownloadAndAllowsLocalImport() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val stagedModel = withContext(Dispatchers.IO) {
            ensureModelReady(context, File(context.filesDir, "media3_device_test_models"))
        }
        val nullSpecDir = File(context.filesDir, "media3_null_spec_device_test").apply {
            deleteRecursively()
            mkdirs()
        }
        val lib = Media3SourceSeparation.create(
            context = context,
            config = Media3SourceSeparationConfig(
                pinnedModelSpec = null,
                modelStorageDir = nullSpecDir,
            ),
        )
        try {
            val officialDownload = withContext(Dispatchers.IO) {
                lib.modelRepository.downloadOfficialModel()
            }
            assertTrue("Expected official download to fail when pinnedModelSpec == null", officialDownload.isFailure)
            val transferState = lib.modelRepository.transferState.value
            assertTrue("Expected LastTransferFailed transferState, got $transferState", transferState is ModelTransferState.LastTransferFailed)
            assertEquals(
                ModelTransferFailureReason.OFFICIAL_SPEC_UNCONFIGURED,
                (transferState as ModelTransferState.LastTransferFailed).reason,
            )

            val imported = withContext(Dispatchers.IO) {
                lib.modelRepository.importLocalModel(Uri.fromFile(stagedModel))
            }
            assertTrue("Local import must succeed with pinnedModelSpec == null: ${imported.exceptionOrNull()}", imported.isSuccess)
            val present = imported.getOrThrow()
            assertEquals(HashMatchStatus.NO_PINNED_SPEC, present.hashMatchStatus)
            assertTrue(present.isAvailableForSession)
        } finally {
            lib.close()
            nullSpecDir.deleteRecursively()
        }
    }

    // -------------------------------------------------------------------------
    // Harness, Runtime/Model Setup, and Self-Contained Audio Synthesizers
    // -------------------------------------------------------------------------

    private fun testPinnedSpec() = PinnedReleaseModelSpec(
        modelId = "causal-bs-tfc-tdf-pool539-fp16",
        contractId = CausalBand5ModelContract.CONTRACT_ID,
        releaseTag = OFFICIAL_TAG,
        assetFileName = TEST_MODEL_FILENAME,
        primaryUrl = OFFICIAL_URL,
        expectedByteSize = OFFICIAL_BYTE_SIZE,
        expectedSha256 = OFFICIAL_SHA256,
    )

    private suspend fun ensureModelReady(
        context: Context,
        storageDir: File,
    ): File {
        val repository = RealSourceSeparationModelRepository(
            context = context,
            pinnedSpec = testPinnedSpec(),
            storageDir = storageDir,
        )
        val initialState = withContext(Dispatchers.IO) { repository.inspectLocalModel() }
        if (initialState is LocalModelState.Present &&
            initialState.hashMatchStatus == HashMatchStatus.MATCHES_PINNED &&
            initialState.file.isFile
        ) {
            return initialState.file
        }
        val cachedFp16 = File(context.cacheDir, TEST_MODEL_FILENAME)
        if (cachedFp16.isFile && cachedFp16.length() == OFFICIAL_BYTE_SIZE) {
            val imported = withContext(Dispatchers.IO) { repository.importLocalModel(Uri.fromFile(cachedFp16)) }
            assertTrue("Import cached FP16 failed: ${imported.exceptionOrNull()}", imported.isSuccess)
            return imported.getOrThrow().file
        }
        val downloaded = withContext(Dispatchers.IO) { repository.downloadOfficialModel() }
        assertTrue("Official FP16 download failed: ${downloaded.exceptionOrNull()}", downloaded.isSuccess)
        val file = downloaded.getOrThrow().file
        withContext(Dispatchers.IO) { file.copyTo(cachedFp16, overwrite = true) }
        return file
    }

    private suspend fun createHarness(
        context: Context,
        enableFloatOutput: Boolean,
        skipSetupIo: Boolean = false,
    ): DevicePlaybackHarness {
        val abi = currentProcessAbi()
        val routeSummary = describeOutputRoute(context)
        val storageDir = File(context.filesDir, "media3_device_test_models")

        if (!skipSetupIo) {
            ensureModelReady(context, storageDir)
        }
        val provider = NativeCpuRuntimeProvider()
        val repository: SourceSeparationModelRepository = RealSourceSeparationModelRepository(
            context = context,
            pinnedSpec = testPinnedSpec(),
            storageDir = storageDir,
        )
        val coordinator = PlaybackSeparationCoordinator(
            context = context,
            runtimeProvider = provider,
            modelRepository = repository,
        )
        val hooksWrapper = ObservingHooksWrapper(coordinator)
        val playerThread = HandlerThread("Media3-DeviceTestPlayer", Process.THREAD_PRIORITY_AUDIO).apply {
            start()
        }
        val events = CopyOnWriteArrayList<SeparationPlaybackEvent>()
        val phaseHistory = CopyOnWriteArrayList<SeparationSessionPhase>()
        val mediaItemTransitions = CopyOnWriteArrayList<String>()
        val flushesAtTransition = ConcurrentHashMap<String, Int>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

        val player = withContext(Dispatchers.Main) {
            val trackSelector = coordinator.createTrackSelector(context)
            val renderersFactory = object : DefaultRenderersFactory(context) {
                override fun buildAudioSink(
                    context: Context,
                    enableFloatOutputParam: Boolean,
                    enableAudioOutputPlaybackParams: Boolean,
                ): AudioSink {
                    val baseSink = DefaultAudioSink.Builder(context)
                        .setEnableFloatOutput(enableFloatOutputParam || enableFloatOutput)
                        .setEnableAudioOutputPlaybackParameters(enableAudioOutputPlaybackParams)
                        .build()
                    return hooksWrapper.wrapAudioSink(baseSink)
                }
            }
                .setEnableAudioFloatOutput(enableFloatOutput)
                .setEnableDecoderFallback(true)

            val built = ExoPlayer.Builder(context)
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setContentType(C.AUDIO_CONTENT_TYPE_MUSIC)
                        .setUsage(C.USAGE_MEDIA)
                        .build(),
                    /* handleAudioFocus = */ false,
                )
                .setTrackSelector(trackSelector)
                .setRenderersFactory(renderersFactory)
                .setPlaybackLooper(playerThread.looper)
                .build()

            hooksWrapper.attachPlayer(built)
            built.addListener(object : Player.Listener {
                override fun onMediaItemTransition(mediaItem: MediaItem?, reason: Int) {
                    mediaItem?.mediaId?.takeIf { it.isNotEmpty() }?.let { id ->
                        hooksWrapper.observingInnerRef.get()?.flushCount?.get()?.let { flushes ->
                            flushesAtTransition[id] = flushes
                        }
                        mediaItemTransitions.add(id)
                        Log.i(TAG, "TRANSITION -> $id | ${coordinator.diagnosticTelemetry()}")
                    }
                }
            })

            scope.launch {
                effectiveAudioOffloadFlow(
                    userAudioOffload = flowOf(true),
                    separationOffloadBlocked = coordinator.isAudioOffloadBlocked,
                ).collect { offloadOn ->
                    built.trackSelectionParameters = built.trackSelectionParameters
                        .buildUpon()
                        .setAudioOffloadPreferences(
                            AudioOffloadPreferences.Builder()
                                .setAudioOffloadMode(
                                    if (offloadOn) {
                                        AudioOffloadPreferences.AUDIO_OFFLOAD_MODE_ENABLED
                                    } else {
                                        AudioOffloadPreferences.AUDIO_OFFLOAD_MODE_DISABLED
                                    },
                                )
                                .setIsGaplessSupportRequired(true)
                                .setIsSpeedChangeSupportRequired(true)
                                .build(),
                        )
                        .build()
                }
            }
            scope.launch {
                coordinator.playbackEvents.collect { events.add(it) }
            }
            scope.launch {
                coordinator.snapshot.collect { snap -> phaseHistory.add(snap.sessionPhase) }
            }
            built
        }

        val observingInner = checkNotNull(hooksWrapper.observingInnerRef.get()) {
            "DefaultRenderersFactory must invoke wrapAudioSink()"
        }
        Log.i(TAG, "Harness ready: abi=$abi route=[$routeSummary] floatOutput=$enableFloatOutput")
        return DevicePlaybackHarness(
            abi = abi,
            routeSummary = routeSummary,
            coordinator = coordinator,
            observingInner = observingInner,
            player = player,
            playerThread = playerThread,
            scope = scope,
            runtimeProvider = provider,
            events = events,
            phaseHistory = phaseHistory,
            mediaItemTransitions = mediaItemTransitions,
            flushesAtTransition = flushesAtTransition,
        )
    }

    private fun describeOutputRoute(context: Context): String {
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val outs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        val bt = outs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP }
        if (bt != null) {
            return "BT_A2DP(${bt.productName})"
        }
        val usb = outs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_USB_DEVICE || it.type == AudioDeviceInfo.TYPE_USB_HEADSET
        }
        if (usb != null) {
            return "USB(${usb.productName})"
        }
        return "SPEAKER"
    }

    private fun currentProcessAbi(): String {
        val abis = if (Process.is64Bit()) Build.SUPPORTED_64_BIT_ABIS else Build.SUPPORTED_32_BIT_ABIS
        return abis.firstOrNull() ?: Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"
    }

    private fun recordViolationIfSeparationOwned(
        kind: String,
        violation: Violation,
        sink: CopyOnWriteArrayList<String>,
    ) {
        val stack = violation.stackTraceToString()
        val isOwned = stack.contains("io.github.wluhwluh.separation.")
        if (isOwned) {
            Log.e(TAG, "SEPARATION STRICTMODE $kind VIOLATION:\n$stack")
            sink.add("$kind: ${violation.message ?: violation.javaClass.simpleName}")
        } else {
            Log.d(TAG, "Ignored non-separation StrictMode $kind notice: ${violation.javaClass.simpleName}")
        }
    }

    private suspend fun awaitCondition(
        description: String,
        timeoutMs: Long,
        onTimeoutDetail: suspend () -> String = { "" },
        predicate: suspend () -> Boolean,
    ) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (SystemClock.elapsedRealtime() < deadline) {
            if (predicate()) return
            delay(25L)
        }
        val detail = runCatching { onTimeoutDetail() }.getOrDefault("")
        val suffix = if (detail.isNotEmpty()) " [$detail]" else ""
        throw AssertionError("Timed out after ${timeoutMs}ms waiting for: $description$suffix")
    }

    private suspend fun measureUntilMs(
        description: String,
        timeoutMs: Long,
        onTimeoutDetail: suspend () -> String = { "" },
        predicate: suspend () -> Boolean,
    ): Long {
        val start = SystemClock.elapsedRealtime()
        awaitCondition(description, timeoutMs, onTimeoutDetail, predicate)
        return SystemClock.elapsedRealtime() - start
    }

    /**
     * Synthesizes a valid RFC 7845 2-channel stereo (mapping_family=0) Ogg/Opus file in pure Kotlin
     * to verify normal stereo Opus separation and same-format encoded gapless transitions.
     */
    private fun ensureSynthesizedOpusStereoOgg(
        context: Context,
        fileName: String,
        durationSec: Int,
    ): File {
        val dir = File(context.cacheDir, "separation_device_clips").apply { mkdirs() }
        val outFile = File(dir, fileName)
        if (outFile.isFile && outFile.length() > 128L) {
            return outFile
        }
        val serial = 0x5E6F7A8B
        val out = ByteArrayOutputStream()

        // Page 0: OpusHead (19 bytes, channels=2, mapping_family=0).
        val opusHead = ByteBuffer.allocate(19).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("OpusHead".toByteArray(Charsets.US_ASCII))
            put(1.toByte()) // version
            put(2.toByte()) // channels (stereo)
            putShort(312.toShort()) // pre-skip
            putInt(48_000) // input sample rate
            putShort(0.toShort()) // output gain
            put(0.toByte()) // channel mapping family = 0 (RTP / stereo)
        }.array()
        out.write(buildOggPage(headerType = 0x02, granulePos = 0L, serial = serial, seq = 0, packets = listOf(opusHead)))

        // Page 1: OpusTags.
        val opusTags = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("OpusTags".toByteArray(Charsets.US_ASCII))
            putInt(4)
            put("test".toByteArray(Charsets.US_ASCII))
            putInt(0)
        }.array()
        out.write(buildOggPage(headerType = 0x00, granulePos = 0L, serial = serial, seq = 1, packets = listOf(opusTags)))

        // Audio pages: 50 x 20ms stereo CELT silence packets per 1 s page (960 samples/packet @ 48 kHz).
        val stereoSilencePacket = byteArrayOf(0xFC.toByte(), 0xFF.toByte(), 0xFE.toByte())
        val packetsPerSecond = 50
        var granule = 0L
        for (sec in 0 until durationSec) {
            val packets = List(packetsPerSecond) { stereoSilencePacket }
            granule += packetsPerSecond * 960L
            val headerType = if (sec == durationSec - 1) 0x04 else 0x00
            out.write(
                buildOggPage(
                    headerType = headerType,
                    granulePos = granule,
                    serial = serial,
                    seq = 2 + sec,
                    packets = packets,
                ),
            )
        }
        outFile.writeBytes(out.toByteArray())
        return outFile
    }

    /**
     * Synthesizes a valid RFC 7845 + RFC 8486 4-channel First-Order Ambisonics (mapping_family=2,
     * 4 uncoupled mono streams) Ogg/Opus file in pure Kotlin so device tests require no pre-pushed
     * binary fixtures.
     */
    private fun ensureSynthesizedOpusAmbisonicsOgg(
        context: Context,
        fileName: String,
        durationSec: Int,
    ): File {
        val dir = File(context.cacheDir, "separation_device_clips").apply { mkdirs() }
        val outFile = File(dir, fileName)
        if (outFile.isFile && outFile.length() > 128L) {
            return outFile
        }
        val serial = 0x1A2B3C4D
        val out = ByteArrayOutputStream()

        // Page 0: OpusHead (25 bytes, channels=4, mapping_family=2, stream_count=4, coupled_count=0).
        val opusHead = ByteBuffer.allocate(25).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("OpusHead".toByteArray(Charsets.US_ASCII))
            put(1.toByte()) // version
            put(4.toByte()) // channels (FOA)
            putShort(312.toShort()) // pre-skip
            putInt(48_000) // input sample rate
            putShort(0.toShort()) // output gain
            put(2.toByte()) // channel mapping family = 2 (Ambisonics ACN/SN3D)
            put(4.toByte()) // stream count N = 4
            put(0.toByte()) // coupled count M = 0
            put(byteArrayOf(0, 1, 2, 3)) // channel mapping
        }.array()
        out.write(buildOggPage(headerType = 0x02, granulePos = 0L, serial = serial, seq = 0, packets = listOf(opusHead)))

        // Page 1: OpusTags.
        val opusTags = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("OpusTags".toByteArray(Charsets.US_ASCII))
            putInt(4)
            put("test".toByteArray(Charsets.US_ASCII))
            putInt(0)
        }.array()
        out.write(buildOggPage(headerType = 0x00, granulePos = 0L, serial = serial, seq = 1, packets = listOf(opusTags)))

        // Audio pages: 50 x 20ms multi-stream silence packets per 1 s page (960 samples/packet @ 48 kHz).
        // Streams 0..2 use RFC 6716 Appendix B self-delimiting framing ([0xF8, 0x02, 0xFF, 0xFE]);
        // final stream 3 uses regular framing ([0xF8, 0xFF, 0xFE]).
        val multiStreamSilencePacket = byteArrayOf(
            0xF8.toByte(), 0x02, 0xFF.toByte(), 0xFE.toByte(),
            0xF8.toByte(), 0x02, 0xFF.toByte(), 0xFE.toByte(),
            0xF8.toByte(), 0x02, 0xFF.toByte(), 0xFE.toByte(),
            0xF8.toByte(), 0xFF.toByte(), 0xFE.toByte(),
        )
        val packetsPerSecond = 50
        var granule = 0L
        for (sec in 0 until durationSec) {
            val packets = List(packetsPerSecond) { multiStreamSilencePacket }
            granule += packetsPerSecond * 960L
            val headerType = if (sec == durationSec - 1) 0x04 else 0x00
            out.write(
                buildOggPage(
                    headerType = headerType,
                    granulePos = granule,
                    serial = serial,
                    seq = 2 + sec,
                    packets = packets,
                ),
            )
        }
        outFile.writeBytes(out.toByteArray())
        return outFile
    }

    private fun buildOggPage(
        headerType: Int,
        granulePos: Long,
        serial: Int,
        seq: Int,
        packets: List<ByteArray>,
    ): ByteArray {
        val body = ByteArrayOutputStream()
        val lacing = ByteArrayOutputStream()
        for (pkt in packets) {
            require(pkt.size < 255) { "Test packet must fit in single Ogg lace segment" }
            lacing.write(pkt.size)
            body.write(pkt)
        }
        val laceBytes = lacing.toByteArray()
        val bodyBytes = body.toByteArray()
        val page = ByteBuffer.allocate(27 + laceBytes.size + bodyBytes.size).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("OggS".toByteArray(Charsets.US_ASCII))
            put(0.toByte()) // stream structure version
            put(headerType.toByte())
            putLong(granulePos)
            putInt(serial)
            putInt(seq)
            putInt(0) // CRC placeholder
            put(laceBytes.size.toByte())
            put(laceBytes)
            put(bodyBytes)
        }.array()
        val crc = oggCrc32(page)
        ByteBuffer.wrap(page, 22, 4).order(ByteOrder.LITTLE_ENDIAN).putInt(crc)
        return page
    }

    private fun oggCrc32(data: ByteArray): Int {
        var crc = 0
        for (b in data) {
            crc = crc xor ((b.toInt() and 0xFF) shl 24)
            repeat(8) {
                crc = if ((crc and Int.MIN_VALUE) != 0) {
                    (crc shl 1) xor 0x04C11DB7
                } else {
                    crc shl 1
                }
            }
        }
        return crc
    }

    private fun ensureSynthesizedPcm16Wav(
        context: Context,
        fileName: String,
        sampleRateHz: Int,
        channelCount: Int,
        durationSec: Int,
    ): File {
        val dir = File(context.cacheDir, "separation_device_clips").apply { mkdirs() }
        val outFile = File(dir, fileName)
        val totalFrames = sampleRateHz * durationSec
        val dataBytes = totalFrames * channelCount * 2
        val expectedSize = 44L + dataBytes.toLong()
        if (outFile.isFile && outFile.length() == expectedSize) {
            return outFile
        }
        BufferedOutputStream(FileOutputStream(outFile), 65_536).use { os ->
            os.write(buildWavHeader(formatTag = 1, sampleRateHz = sampleRateHz, channelCount = channelCount, bitsPerSample = 16, dataBytes = dataBytes))
            val chunkFrames = 4_096
            val buf = ByteBuffer.allocate(chunkFrames * channelCount * 2).order(ByteOrder.LITTLE_ENDIAN)
            var frame = 0
            while (frame < totalFrames) {
                val n = minOf(chunkFrames, totalFrames - frame)
                buf.clear()
                for (i in 0 until n) {
                    val t = (frame + i).toDouble() / sampleRateHz.toDouble()
                    val vocal = 0.25 * sin(2.0 * PI * 440.0 * t) + 0.15 * sin(2.0 * PI * 880.0 * t)
                    val accomp = 0.18 * sin(2.0 * PI * 110.0 * t) + 0.10 * sin(2.0 * PI * 2_600.0 * t)
                    for (c in 0 until channelCount) {
                        val s = ((vocal + accomp * (0.85 + 0.03 * c)) * 32_767.0).roundToInt().coerceIn(-32_768, 32_767)
                        buf.putShort(s.toShort())
                    }
                }
                os.write(buf.array(), 0, n * channelCount * 2)
                frame += n
            }
        }
        return outFile
    }

    private fun ensureSynthesizedFloat32Wav(
        context: Context,
        fileName: String,
        sampleRateHz: Int,
        channelCount: Int,
        durationSec: Int,
    ): File {
        val dir = File(context.cacheDir, "separation_device_clips").apply { mkdirs() }
        val outFile = File(dir, fileName)
        val totalFrames = sampleRateHz * durationSec
        val dataBytes = totalFrames * channelCount * 4
        val expectedSize = 44L + dataBytes.toLong()
        if (outFile.isFile && outFile.length() == expectedSize) {
            return outFile
        }
        BufferedOutputStream(FileOutputStream(outFile), 65_536).use { os ->
            os.write(buildWavHeader(formatTag = 3, sampleRateHz = sampleRateHz, channelCount = channelCount, bitsPerSample = 32, dataBytes = dataBytes))
            val chunkFrames = 4_096
            val buf = ByteBuffer.allocate(chunkFrames * channelCount * 4).order(ByteOrder.LITTLE_ENDIAN)
            var frame = 0
            while (frame < totalFrames) {
                val n = minOf(chunkFrames, totalFrames - frame)
                buf.clear()
                for (i in 0 until n) {
                    val t = (frame + i).toDouble() / sampleRateHz.toDouble()
                    val sample = (0.28 * sin(2.0 * PI * 440.0 * t) + 0.16 * sin(2.0 * PI * 130.0 * t)).toFloat()
                    for (c in 0 until channelCount) {
                        buf.putFloat(sample * (1.0f - 0.05f * c))
                    }
                }
                os.write(buf.array(), 0, n * channelCount * 4)
                frame += n
            }
        }
        return outFile
    }

    private fun buildWavHeader(
        formatTag: Int,
        sampleRateHz: Int,
        channelCount: Int,
        bitsPerSample: Int,
        dataBytes: Int,
    ): ByteArray {
        val blockAlign = channelCount * (bitsPerSample / 8)
        val byteRate = sampleRateHz * blockAlign
        return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + dataBytes)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16)
            putShort(formatTag.toShort())
            putShort(channelCount.toShort())
            putInt(sampleRateHz)
            putInt(byteRate)
            putShort(blockAlign.toShort())
            putShort(bitsPerSample.toShort())
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataBytes)
        }.array()
    }

    companion object {
        private const val TAG = "PlaybackSepDeviceTest"
        private const val TEST_MODEL_FILENAME = "pool539-200k-fp16.tflite"
        private const val OFFICIAL_URL =
            "https://github.com/WluhWluh/causal-bs-tfc-tdf/releases/download/v1.0.0/pool539-200k-fp16.tflite"
        private const val OFFICIAL_TAG = "v1.0.0"
        private const val OFFICIAL_SHA256 = "8ee06e8d67d803c30f4068b4267abfc7517fee0b1ece410e10da95f8b247ecd2"
        private const val OFFICIAL_BYTE_SIZE = 2_608_148L
    }
}
