package io.github.wluhwluh.separation.media3.playback

import android.os.Handler
import android.os.Looper
import androidx.annotation.OptIn
import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.common.MimeTypes
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioOffloadSupport
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.audio.ForwardingAudioSink
import io.github.wluhwluh.separation.core.dsp.AudioFormatGate
import io.github.wluhwluh.separation.core.dsp.AudioFormatValidationResult
import io.github.wluhwluh.separation.core.dsp.PcmFloatConverter
import io.github.wluhwluh.separation.core.diagnostics.SeparationDiagnostics
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.EngineFormatFailureReason
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.model.StemMixGains
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SeparationUnsupportedReason
import io.github.wluhwluh.separation.media3.model.UnsupportedNoticeTrigger
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.ceil
import kotlin.math.roundToLong

/**
 * State and transient-event observer notified by [SourceSeparationAudioSink].
 */
internal interface SeparationSinkCallbacks {
    fun onSessionPhaseChanged(phase: SeparationSessionPhase, isAudioOffloadBlocked: Boolean) {}
    fun onPlaybackActiveChanged(isPlaying: Boolean) {}
    fun onUnsupportedTrackBypassed(
        reason: SeparationUnsupportedReason,
        trigger: UnsupportedNoticeTrigger,
    ) {}
    fun onOverloadDetected(
        consecutiveCount: Int,
        lastElapsedMs: Double,
        effectiveBudgetMs: Double,
    ) {}
    /**
     * Notified when wet frames starve during a suppressed overlap/grace window without disabling
     * this sink, allowing the coordinator to shed lower-priority overlapping decks.
     */
    fun onOverlapContention() {}
    fun onSinkReleased() {}
}

/**
 * Real-time causal source-separation decorator wrapping Media3's `DefaultAudioSink`.
 *
 * Sits upstream of downstream `AudioProcessor`s (Balance, ReplayGain, SkipSilence, Sonic, custom EQ)
 * and system `AudioEffect` chains while remaining natively compatible with `audioFloatOutput` Hi-Res PCM pipelines.
 */
@OptIn(UnstableApi::class)
internal class SourceSeparationAudioSink(
    private val inner: AudioSink,
    private val trackBridge: SeparationTrackBridge,
    private val passthroughProbe: PassthroughFallbackProbe,
    private val workerExecutor: SeparationWorkerPool.StreamHandle,
    private val wetStemRingBuffer: WetStemRingBuffer,
    private val overloadTracker: SeparationOverloadTracker,
    private val calibrator: DownstreamLatencyCalibrator = DownstreamLatencyCalibrator(),
    private val hiddenSeekPrerollController: HiddenSeekPrerollController = HiddenSeekPrerollController(),
    private val callbacks: SeparationSinkCallbacks = object : SeparationSinkCallbacks {},
    private val isPausedRefillEligible: () -> Boolean = { false },
    private val isOverloadAutoDisableSuppressed: () -> Boolean = { false },
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val prefillMaxMs: Long = DEFAULT_PREFILL_MAX_MS,
    private val absorbLeadWaitMaxMs: Long = DEFAULT_ABSORB_LEAD_WAIT_MAX_MS,
    private val eosHardTimeoutMs: Long = DEFAULT_EOS_HARD_TIMEOUT_MS,
    private val pausedRefillTargetUs: Long = DEFAULT_PAUSED_REFILL_TARGET_US,
    private val graceReleaseDelayMs: Long = SeparationWorkerPool.DEFAULT_GRACE_RELEASE_DELAY_MS,
) : ForwardingAudioSink(inner) {

    internal enum class SinkState {
        BYPASS,
        BYPASS_UNSUPPORTED,
        PREFILL_WET,
        ABSORB_LEAD,
        HIDDEN_PREROLL,
        PRIME_DRY,
        RUN_WET,
        GRACE_UNITY,
        DRAIN_TO_BYPASS,
    }

    private enum class DrainTarget {
        BYPASS,
        BYPASS_UNSUPPORTED,
    }

    private enum class RemixSource {
        WET_STEMS,
        DRY_PCM,
    }

    private sealed interface ControlCommand {
        data object Enable : ControlCommand
        data object ManualDisable : ControlCommand
        data object ForceDisable : ControlCommand
        data object GraceExpired : ControlCommand
        data class FormatRejected(
            val generation: Long,
            val unsupportedReason: SeparationUnsupportedReason,
            val alreadyNotified: Boolean,
        ) : ControlCommand
    }

    private data class FormatEvaluation(
        val audioSinkConfig: AudioSink.AudioSinkConfig,
        val periodUid: Any?,
        val separationFormat: SeparationAudioFormat?,
        val unsupportedReason: SeparationUnsupportedReason?,
    ) {
        val isSupported: Boolean
            get() = separationFormat != null && unsupportedReason == null
    }

    private sealed interface BoundaryEvent {
        val boundaryFrame: Long

        data class OutputStreamOffset(
            override val boundaryFrame: Long,
            val offsetUs: Long,
        ) : BoundaryEvent

        data class Discontinuity(
            override val boundaryFrame: Long,
            var newAnchorPtsUs: Long = DownstreamLatencyCalibrator.TIME_UNSET,
        ) : BoundaryEvent

        data class SameFormatConfig(
            override val boundaryFrame: Long,
            val config: AudioSink.AudioSinkConfig,
        ) : BoundaryEvent
    }

    private data class PendingCrossFormatTransition(
        val evaluation: FormatEvaluation,
        val outputStreamOffsetUs: Long?,
        val eosStartMs: Long,
    )

    // Audio-thread owned DSP bridge buffers.
    private val dryRing = DryHistoryRingBuffer()
    private val gainMixer = StemGainRampMixer()
    private var wetVocalScratch: FloatArray = EMPTY_FLOATS
    private var wetAccompScratch: FloatArray = EMPTY_FLOATS
    private var outputByteBuffer: ByteBuffer = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder())

    // Single outer listener wrapper preserved across MediaCodecAudioRenderer <-> FfmpegAudioRenderer swaps.
    @Volatile
    private var downstreamListener: AudioSink.Listener? = null
    private val interceptingListener = InterceptingSinkListener()

    // Cross-thread control signals (written by coordinator/worker, applied safely on audio thread).
    @Volatile
    private var desiredEnabled: Boolean = false

    @Volatile
    private var userTargetGains: StemMixGains = SourceSeparationMixCurve.UNITY_GAINS

    private val graceActive = AtomicBoolean(false)
    private val sessionReadyVersion = AtomicLong(0L)
    private val pausedRefillPendingOnSessionReady = AtomicBoolean(false)
    private val pendingPausedInnerRemix = AtomicBoolean(false)
    private val pendingRouteRecalibration = AtomicBoolean(false)

    @Volatile
    private var workerEosCompletedGeneration: Long = -1L

    // Debug-only post-seek trace state; reset whenever a new generation/ring set is prepared.
    private var diagFirstPcmLogged = false
    private var diagChunkSubmitsLogged = 0
    private var diagOutputChunksLogged = 0
    private var diagDryFramesSinceReset = 0L
    private var diagWetCaughtUpLogged = false

    // One-shot manual-seek hidden pre-roll state (audio-thread owned; populated from the armed token).
    private var pendingHiddenPreroll: HiddenSeekPrerollController.Request? = null
    private var hiddenPrerollToken: Long = 0L
    private var hiddenRawDropToken: Long = 0L
    private var hiddenPrerollLeadFrames: Long = 0L
    private var hiddenPrerollTargetPtsUs: Long = DownstreamLatencyCalibrator.TIME_UNSET
    private var hiddenPrerollStartMs: Long = TIME_UNSET_MS
    private var hiddenPrerollTargetInputMs: Long = TIME_UNSET_MS
    private var hiddenPrerollDeferredDrainTarget: DrainTarget? = null
    private var hiddenPumpHandler: Handler? = null
    private var hiddenPumpRunnable: Runnable? = null
    private var hiddenPumpToken: Long = 0L
    private var hiddenRawDropFramesRemaining: Long = 0L
    private var hiddenRawDropTotalFrames: Long = 0L
    private var hiddenRawDropFrameSizeBytes: Int = 0
    private var hiddenRawDropTargetPtsUs: Long = DownstreamLatencyCalibrator.TIME_UNSET

    @Volatile
    var currentState: SinkState = SinkState.BYPASS
        private set

    @Volatile
    var currentPhase: SeparationSessionPhase = SeparationSessionPhase.IDLE
        private set

    @Volatile
    var currentUnsupportedReason: SeparationUnsupportedReason? = null
        private set

    private val pendingControlCommand = AtomicReference<ControlCommand?>(null)
    // Serializes cross-thread phase/offload-lock publications (audio, UI, worker, grace timer) so
    // an older GRACE_UNITY/BYPASS_UNSUPPORTED callback cannot overwrite a newer IDLE release.
    private val phasePublishLock = Any()

    // Audio-thread playback & state-machine state (fields read across threads are @Volatile).
    @Volatile
    private var activeEval: FormatEvaluation? = null
    @Volatile
    private var latestOutputStreamOffsetUs: Long? = null
    private var verifiedOutputStreamOffsetUs: Long? = null
    private var offsetCandidateAwaitingPcm: Boolean = false
    @Volatile
    private var isPlaying: Boolean = false
    private var playbackSpeed: Float = 1.0f
    private var skipSilenceEnabled: Boolean = false
    private var playedSinceInnerReset: Boolean = false
    @Volatile
    private var drainTarget: DrainTarget = DrainTarget.BYPASS

    // Stream frame & PTS tracking.
    @Volatile
    private var activeGeneration: Long = 0L
    @Volatile
    private var enginePreparedForGeneration: Boolean = false
    private var preparedSessionVersion: Long = -1L
    private var engineSubmittedCursor: Long = 0L
    private var engineEosSubmitted: Boolean = false

    private var outputAnchorFrame: Long = 0L
    private var outputAnchorPtsUs: Long = DownstreamLatencyCalibrator.TIME_UNSET
    private var firstWrittenPtsUs: Long = DownstreamLatencyCalibrator.TIME_UNSET
    private var lastWrittenEndPtsUs: Long = DownstreamLatencyCalibrator.TIME_UNSET
    private var lastDispatchedBoundaryFrame: Long = 0L
    @Volatile
    private var writtenFramesSinceReset: Long = 0L
    @Volatile
    private var lastInnerWrittenWasWet: Boolean = false
    @Volatile
    private var lastInnerWrittenGains: StemMixGains? = null

    // Preserved across inner.handleBuffer() == false retries for reference-identity compliance.
    private var bypassInnerPendingBuffer: ByteBuffer? = null
    private var bypassInnerPendingPtsUs: Long = 0L
    private var innerPendingBuffer: ByteBuffer? = null
    private var innerPendingPtsUs: Long = 0L
    private var innerPendingFrameCount: Int = 0
    private var innerPendingWasDry: Boolean = false
    private var innerPendingIsRemix: Boolean = false
    private var innerPendingRemixTrimFrames: Int = 0

    // Active play()-time in-memory inner remix state (only remains active if inner backpressures).
    private var remixActive: Boolean = false
    private var remixSource: RemixSource = RemixSource.WET_STEMS
    private var remixNextFrame: Long = 0L
    private var remixTargetEndFrame: Long = 0L
    private var remixPendingTrimPrefixFrames: Int = 0
    private var remixTrimPtsUs: Long = 0L
    private var trimZeroScratch: FloatArray = EMPTY_FLOATS

    // Ordered track-boundary events queued at inputCursor and executed at writeCursor.
    private val boundaryQueue = ArrayDeque<BoundaryEvent>()
    private var pendingDiscontinuityForNextInput: BoundaryEvent.Discontinuity? = null
    private var pendingCrossFormatTransition: PendingCrossFormatTransition? = null

    // Prefill, lead absorption, paused refill, EOS, and throttling telemetry.
    private var prefillFirstFrameMs: Long = TIME_UNSET_MS
    private var absorbLeadStartMs: Long = TIME_UNSET_MS
    @Volatile
    private var pausedRefillActive: Boolean = false
    @Volatile
    private var pausedRefillWrittenFrames: Long = 0L
    @Volatile
    private var hasBufferedDryInInner: Boolean = false
    private var eosRequested: Boolean = false
    @Volatile
    private var eosForwardedToInner: Boolean = false
    private var eosStartMs: Long = TIME_UNSET_MS
    private var lastThrottledWallMs: Long = TIME_UNSET_MS
    private var lastHandleBufferWallMs: Long = TIME_UNSET_MS
    private var inQuiescencePump: Boolean = false
    private var lastWetUnderrunMarkedMs: Long = TIME_UNSET_MS
    private var overlapWetStarvationStartMs: Long = TIME_UNSET_MS
    private var resumeWetWithRampAfterDryFallback: Boolean = false
    private var awaitingPostResumeAdvance: Boolean = false
    private var resumeAnchorInnerPosUs: Long = DownstreamLatencyCalibrator.TIME_UNSET
    private var throttleStallAnchorInnerPosUs: Long = DownstreamLatencyCalibrator.TIME_UNSET
    private var throttleStallStartMs: Long = TIME_UNSET_MS

    val isAudioOffloadBlocked: Boolean
        get() = isSeparationEffectivelyActive()

    // -------------------------------------------------------------------------
    // External Control API (called by coordinator / UI / worker callbacks)
    // -------------------------------------------------------------------------

    /**
     * Returns whether the next manual seek may arm hidden pre-roll without risking an unbypassable
     * timeline offset. Cross-thread safe: reads only volatile sink state while the host is about to
     * issue the raw player seek on its application thread.
     */
    internal fun canArmHiddenSeekPreroll(): Boolean {
        val eval = activeEval ?: return false
        if (!desiredEnabled || !eval.isSupported || eval.separationFormat == null) return false
        val streamOffsetUs = latestOutputStreamOffsetUs
        if (streamOffsetUs == null || streamOffsetUs == C.TIME_UNSET) return false
        return when (currentState) {
            SinkState.PREFILL_WET,
            SinkState.ABSORB_LEAD,
            SinkState.HIDDEN_PREROLL,
            SinkState.PRIME_DRY,
            SinkState.RUN_WET,
            SinkState.GRACE_UNITY,
            -> true

            SinkState.BYPASS,
            SinkState.BYPASS_UNSUPPORTED,
            SinkState.DRAIN_TO_BYPASS,
            -> false
        }
    }

    /**
     * Enables or manually disables separation with the user's persisted [blend].
     * Manual disable enters the unity-gain grace period unless currently in `BYPASS_UNSUPPORTED`.
     */
    fun setSeparationEnabled(enabled: Boolean, blend: Float) {
        if (SeparationDiagnostics.enabled) {
            SeparationDiagnostics.event(
                "CONTROL",
                "enabled=$enabled blend=$blend state=$currentState sessionReady=${workerExecutor.isSessionReady}",
            )
        }
        val gains = SourceSeparationMixCurve.gainsForBlend(blend)
        userTargetGains = gains
        if (enabled) {
            desiredEnabled = true
            graceActive.set(false)
            workerExecutor.cancelGraceRelease()
            pendingControlCommand.set(ControlCommand.Enable)

            val eval = activeEval
            if (eval != null && !eval.isSupported) {
                pausedRefillPendingOnSessionReady.set(false)
                currentUnsupportedReason = eval.unsupportedReason
                if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                    transitionState(SinkState.BYPASS_UNSUPPORTED)
                }
                eval.unsupportedReason?.let { reason ->
                    callbacks.onUnsupportedTrackBypassed(
                        reason = reason,
                        trigger = UnsupportedNoticeTrigger.ENABLED_ON_UNSUPPORTED_TRACK,
                    )
                }
                return
            }

            val canRemixInMemoryOnPlay = !isPlaying &&
                writtenFramesSinceReset > 0L &&
                (currentState == SinkState.RUN_WET || currentState == SinkState.GRACE_UNITY) &&
                enginePreparedForGeneration &&
                workerExecutor.isSessionReady
            if (canRemixInMemoryOnPlay) {
                pausedRefillPendingOnSessionReady.set(false)
                val needsRemix = !lastInnerWrittenWasWet || lastInnerWrittenGains != gains
                pendingPausedInnerRemix.set(needsRemix)
                publishPhase()
                return
            }

            val pausedEligibleNow = shouldTriggerPausedZeroOffsetRefillNow()
            pausedRefillPendingOnSessionReady.set(pausedEligibleNow)
            workerExecutor.ensureSessionStarted()
            if (pausedEligibleNow &&
                workerExecutor.isSessionReady &&
                pausedRefillPendingOnSessionReady.compareAndSet(true, false)
            ) {
                armPausedZeroOffsetRefillAndTrigger()
            } else {
                publishPhase()
            }
        } else {
            desiredEnabled = false
            pausedRefillPendingOnSessionReady.set(false)
            pausedRefillActive = false
            if (currentState == SinkState.BYPASS_UNSUPPORTED || currentState == SinkState.BYPASS) {
                graceActive.set(false)
                pendingPausedInnerRemix.set(false)
                pendingControlCommand.set(ControlCommand.ForceDisable)
                workerExecutor.releaseSessionNow()
                currentUnsupportedReason = null
                // Why publish unconditionally even when already in BYPASS: setSeparationEnabled(true)
                // published isAudioOffloadBlocked=true for idle/standby decks (such as a dual-deck
                // player's unused secondary deck) whose handleBuffer() may never run to consume
                // ForceDisable, which would otherwise keep the coordinator's offload lock forever.
                transitionState(SinkState.BYPASS)
                return
            }
            graceActive.set(true)
            pendingControlCommand.set(ControlCommand.ManualDisable)
            workerExecutor.scheduleGraceRelease(delayMs = graceReleaseDelayMs) {
                onGracePeriodExpired()
            }
            if (!isPlaying || eosForwardedToInner) {
                publishPausedDisablePhase()
            }
        }
    }

    /**
     * Updates the live target blend while separation is active.
     *
     * When [isCommit] is `true` while paused with previously written wet frames in `inner`, arms
     * a zero-rewarm in-memory stem re-mix on the next [play] call so playback resumes immediately
     * at the committed ratio without resetting causal model caches.
     */
    fun setUserBlend(blend: Float, isCommit: Boolean = false) {
        val gains = SourceSeparationMixCurve.gainsForBlend(blend)
        userTargetGains = gains
        if (isCommit && !isPlaying && desiredEnabled && writtenFramesSinceReset > 0L) {
            val state = currentState
            if (state == SinkState.RUN_WET ||
                state == SinkState.PREFILL_WET ||
                state == SinkState.GRACE_UNITY
            ) {
                val needsRemix = !lastInnerWrittenWasWet || lastInnerWrittenGains != gains
                pendingPausedInnerRemix.set(needsRemix)
            }
        }
    }

    /**
     * Immediately disables separation, skips the unity-gain grace period, and releases the
     * inference session (used for overload, initialization/runtime fault, or Bit-Perfect).
     */
    fun forceDisableImmediately() {
        desiredEnabled = false
        graceActive.set(false)
        pausedRefillPendingOnSessionReady.set(false)
        pausedRefillActive = false
        pendingControlCommand.set(ControlCommand.ForceDisable)
        workerExecutor.releaseSessionNow()
        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            pendingPausedInnerRemix.set(false)
            currentUnsupportedReason = null
            transitionState(SinkState.BYPASS)
        } else if (!isPlaying || eosForwardedToInner) {
            publishPausedDisablePhase()
        }
    }

    /**
     * Thread-safe signal that the active audio output route changed (e.g. speaker, wired, or
     * Bluetooth); consumed on the audio thread to re-arm latency calibration without flushing.
     */
    fun notifyAudioRouteChanged() {
        pendingRouteRecalibration.set(true)
    }

    /** Invoked when background session initialization finishes. */
    fun onWorkerSessionReady() {
        if (SeparationDiagnostics.enabled) {
            SeparationDiagnostics.event(
                "SESSION_READY",
                "state=$currentState desired=$desiredEnabled gen=$activeGeneration " +
                    "prepared=$enginePreparedForGeneration",
            )
        }
        sessionReadyVersion.incrementAndGet()
        if (!desiredEnabled) return
        if (currentState == SinkState.HIDDEN_PREROLL && hiddenPrerollToken != 0L) {
            // A cold/slow session may outlive the initial bounded polling window; restart the
            // pump now that worker output can actually become available.
            startHiddenPrerollPumpPolling(hiddenPrerollToken)
        }
        if (pausedRefillPendingOnSessionReady.compareAndSet(true, false) &&
            shouldTriggerPausedZeroOffsetRefillNow()
        ) {
            armPausedZeroOffsetRefillAndTrigger()
        } else {
            publishPhase()
        }
    }

    /** Invoked when the worker's format validation rejects a stream asynchronously. */
    fun onWorkerFormatRejected(generation: Long, reason: EngineFormatFailureReason) {
        if (generation != activeGeneration || !desiredEnabled) return
        val unsupportedReason = when (reason) {
            EngineFormatFailureReason.UNSUPPORTED_SAMPLE_RATE,
            EngineFormatFailureReason.UNSUPPORTED_CHANNEL_COUNT,
            EngineFormatFailureReason.INVALID_CHANNEL_MAPPING,
            -> SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED
        }
        val notifyNow = !isPlaying && currentState != SinkState.BYPASS_UNSUPPORTED
        pendingControlCommand.set(
            ControlCommand.FormatRejected(
                generation = generation,
                unsupportedReason = unsupportedReason,
                alreadyNotified = notifyNow,
            ),
        )
        if (notifyNow) {
            synchronized(phasePublishLock) {
                if (!desiredEnabled) return
                currentUnsupportedReason = unsupportedReason
                currentPhase = SeparationSessionPhase.BYPASS_UNSUPPORTED
                callbacks.onSessionPhaseChanged(
                    phase = SeparationSessionPhase.BYPASS_UNSUPPORTED,
                    isAudioOffloadBlocked = isSeparationEffectivelyActive(),
                )
            }
            callbacks.onUnsupportedTrackBypassed(
                reason = unsupportedReason,
                trigger = UnsupportedNoticeTrigger.TRACK_CHANGED_TO_UNSUPPORTED,
            )
        }
    }

    /** Invoked when background `drainEos()` finishes writing all tail frames into `WetStemRingBuffer`. */
    fun onWorkerEosDrained(generation: Long) {
        workerEosCompletedGeneration = generation
    }

    /** Invoked when the 15-second unity-gain grace timer expires. */
    fun onGracePeriodExpired() {
        if (desiredEnabled) return
        graceActive.set(false)
        while (true) {
            if (desiredEnabled) return
            val existing = pendingControlCommand.get()
            if (existing is ControlCommand.Enable || existing is ControlCommand.ForceDisable) return
            if (pendingControlCommand.compareAndSet(existing, ControlCommand.GraceExpired)) break
        }
        if (!isPlaying || eosForwardedToInner) {
            if (currentState == SinkState.BYPASS) {
                publishPhase()
            } else {
                // While paused or already past EOS, handleBuffer() is idle; immediately release
                // offload lock on phase observers.
                publishPausedDisablePhase()
            }
        }
    }

    // -------------------------------------------------------------------------
    // Media3 AudioSink Overrides
    // -------------------------------------------------------------------------

    override fun setListener(listener: AudioSink.Listener) {
        downstreamListener = listener
        super.setListener(interceptingListener)
    }

    override fun supportsFormat(format: Format): Boolean {
        return getFormatSupport(format) != AudioSink.SINK_FORMAT_UNSUPPORTED
    }

    override fun getFormatSupport(format: Format): Int {
        val baseSupport = super.getFormatSupport(format)
        if (baseSupport == AudioSink.SINK_FORMAT_UNSUPPORTED) return baseSupport
        if (!isSeparationEffectivelyActive()) return baseSupport

        val mime = format.sampleMimeType
        if (mime != null && !MimeTypes.AUDIO_RAW.equals(mime, ignoreCase = true)) {
            // Only block compressed passthrough when a local PCM decoder fallback exists.
            if (passthroughProbe.hasLocalPcmDecoder(mime)) {
                return AudioSink.SINK_FORMAT_UNSUPPORTED
            }
        }
        return baseSupport
    }

    override fun getFormatOffloadSupport(format: Format): AudioOffloadSupport {
        if (isSeparationEffectivelyActive()) {
            return AudioOffloadSupport.DEFAULT_UNSUPPORTED
        }
        return super.getFormatOffloadSupport(format)
    }

    override fun setOutputStreamOffsetUs(outputStreamOffsetUs: Long) {
        val previousLatest = latestOutputStreamOffsetUs
        latestOutputStreamOffsetUs = outputStreamOffsetUs
        if (verifiedOutputStreamOffsetUs == null) {
            verifiedOutputStreamOffsetUs = outputStreamOffsetUs
            offsetCandidateAwaitingPcm = false
        } else if (previousLatest != outputStreamOffsetUs) {
            // Why defer verification: ExoPlayer advances outputStreamOffsetUs when crossing to a
            // gapless playlist period, but this pipeline's decoder can keep emitting PCM timestamps
            // in the previous offset domain. Adopt the new offset only if the next PCM timestamp is
            // consistent with it; otherwise hidden seek would compute a targetPtsUs hundreds of
            // seconds off and drop raw PCM forever.
            offsetCandidateAwaitingPcm = true
        }
        val pendingCross = pendingCrossFormatTransition
        if (pendingCross != null) {
            pendingCrossFormatTransition = pendingCross.copy(outputStreamOffsetUs = outputStreamOffsetUs)
            return
        }
        val pipelineHasPendingAudio =
            currentState != SinkState.BYPASS &&
                currentState != SinkState.BYPASS_UNSUPPORTED &&
                (remixActive || dryRing.bufferedLeadFrames > 0 || innerPendingBuffer != null)
        if (!pipelineHasPendingAudio) {
            if (currentState != SinkState.BYPASS && currentState != SinkState.BYPASS_UNSUPPORTED) {
                lastDispatchedBoundaryFrame = maxOf(lastDispatchedBoundaryFrame, dryRing.writeCursorFrames)
            }
            super.setOutputStreamOffsetUs(outputStreamOffsetUs)
        } else {
            boundaryQueue.addLast(
                BoundaryEvent.OutputStreamOffset(
                    boundaryFrame = dryRing.totalWrittenFrames,
                    offsetUs = outputStreamOffsetUs,
                ),
            )
        }
    }

    override fun setSkipSilenceEnabled(skipSilenceEnabled: Boolean) {
        this.skipSilenceEnabled = skipSilenceEnabled
        super.setSkipSilenceEnabled(skipSilenceEnabled)
    }

    override fun setPlaybackParameters(playbackParameters: PlaybackParameters) {
        val newSpeed = if (playbackParameters.speed.isFinite() && playbackParameters.speed > 0f) {
            playbackParameters.speed
        } else {
            1.0f
        }
        val prevSpeed = playbackSpeed
        val speedChanged = kotlin.math.abs(newSpeed - prevSpeed) > 1e-4f
        playbackSpeed = newSpeed
        if (speedChanged) {
            calibrator.onPlaybackSpeedChanged(previousSpeed = prevSpeed, newSpeed = newSpeed)
        }
        super.setPlaybackParameters(playbackParameters)
    }

    override fun configure(audioSinkConfig: AudioSink.AudioSinkConfig) {
        applyPendingControlCommands(inHandleBuffer = false)
        val newEval = evaluateConfig(audioSinkConfig)
        val prevEval = activeEval

        // Fast path when separation is completely bypassed or no active frames are buffered yet.
        val pipelineHasPendingAudio =
            currentState != SinkState.BYPASS &&
                currentState != SinkState.BYPASS_UNSUPPORTED &&
                (remixActive || dryRing.bufferedLeadFrames > 0 || innerPendingBuffer != null)

        if (!pipelineHasPendingAudio) {
            val isSamePeriod = prevEval != null && prevEval.periodUid == newEval.periodUid
            val isSameFormatAndSupport =
                prevEval != null &&
                    prevEval.separationFormat == newEval.separationFormat &&
                    prevEval.unsupportedReason == newEval.unsupportedReason

            // Duplicate configure() on the same periodUid (e.g. MP2 double configure): idempotent update.
            if (isSamePeriod && isSameFormatAndSupport) {
                activeEval = newEval
                super.configure(audioSinkConfig)
                return
            }

            super.configure(audioSinkConfig)
            if (prevEval != null && prevEval.separationFormat != newEval.separationFormat) {
                calibrator.onFormatChanged()
            } else {
                calibrator.onStreamReset()
            }
            installActiveFormatImmediately(
                newEval = newEval,
                isNewTrack = prevEval == null || prevEval.periodUid != newEval.periodUid,
                fromCrossFormatTransition = false,
            )
            return
        }

        // Active pipeline with buffered audio: 3-way dispatch by (periodUid, PCM/channel layout, support).
        val samePeriod = prevEval != null && prevEval.periodUid == newEval.periodUid
        val samePcmAndSupport =
            prevEval != null &&
                prevEval.separationFormat == newEval.separationFormat &&
                prevEval.unsupportedReason == newEval.unsupportedReason

        when {
            // Path A: duplicate configure() for the exact same periodUid and PCM layout -> idempotent.
            samePeriod && samePcmAndSupport -> {
                activeEval = newEval
                if (prevEval.audioSinkConfig != audioSinkConfig) {
                    boundaryQueue.addLast(
                        BoundaryEvent.SameFormatConfig(
                            boundaryFrame = dryRing.totalWrittenFrames,
                            config = audioSinkConfig,
                        ),
                    )
                }
            }

            // Path B: same-format gapless transition (new periodUid, identical PCM & supported) ->
            // preserve causal engine continuity and forward config at writeCursor in arrival order.
            !samePeriod && samePcmAndSupport && newEval.isSupported -> {
                activeEval = newEval
                boundaryQueue.addLast(
                    BoundaryEvent.SameFormatConfig(
                        boundaryFrame = dryRing.totalWrittenFrames,
                        config = audioSinkConfig,
                    ),
                )
            }

            // Path C: cross-format or support-status change -> drain old track before reconfiguring.
            else -> {
                cancelPendingHiddenPreroll()
                val boundary = dryRing.totalWrittenFrames
                boundaryQueue.removeAll {
                    it is BoundaryEvent.OutputStreamOffset && it.boundaryFrame == boundary
                }
                pendingCrossFormatTransition = PendingCrossFormatTransition(
                    evaluation = newEval,
                    outputStreamOffsetUs = latestOutputStreamOffsetUs,
                    eosStartMs = clockMs(),
                )
                submitTrailingFramesAndEos()
            }
        }
    }

    override fun play() {
        val playbackStateChanged = !isPlaying
        isPlaying = true
        pausedRefillPendingOnSessionReady.set(false)
        if (pausedRefillActive) {
            pausedRefillActive = false
            if (currentState == SinkState.PREFILL_WET && pausedRefillWrittenFrames > 0L) {
                gainMixer.snapToGains(userTargetGains)
                transitionState(SinkState.RUN_WET)
            }
        }
        if (playbackStateChanged && currentState == SinkState.HIDDEN_PREROLL && hiddenPrerollToken != 0L) {
            // Paused wall time must not consume the hidden prefill budget; resume counts playing
            // time from a fresh target-input stamp and restarts the bounded pump polling window.
            hiddenPrerollTargetInputMs = TIME_UNSET_MS
            startHiddenPrerollPumpPolling(hiddenPrerollToken)
        }
        var flushedInnerInRemix = false
        if (pendingPausedInnerRemix.getAndSet(false)) {
            flushedInnerInRemix = performPausedInnerRemixBeforePlay()
        }
        val shouldArmResumeAdvanceLatch = playbackStateChanged &&
            !flushedInnerInRemix &&
            playedSinceInnerReset &&
            currentState != SinkState.BYPASS &&
            currentState != SinkState.BYPASS_UNSUPPORTED
        if (playbackStateChanged) {
            callbacks.onPlaybackActiveChanged(isPlaying = true)
        }
        super.play()
        if (shouldArmResumeAdvanceLatch) {
            // Why bypass steady-state throttling until inner advances past this post-play anchor:
            // on Android 12+, a RESUMING AudioTrack requires FrmRdy >= startThresholdInFrames
            // (defaulting to full buffer capacity) before AudioFlinger advances Server, and times
            // out to CBLK_DISABLED otherwise. Because AudioTrack::releaseBuffer()
            // (restartIfDisabled) and maybeReportUnderrun() only run inside write(), throttling
            // writes while innerPosUs stays frozen deadlocks output in silence until flush/seek or
            // GRACE_UNITY expiry. Sampling after super.play() guarantees AudioTrackPositionTracker
            // has already reset its timestamp poller back to the playhead domain.
            awaitingPostResumeAdvance = true
            resumeAnchorInnerPosUs = normalizedInnerPositionUs()
            lastThrottledWallMs = TIME_UNSET_MS
        }
        // Reset the input-quiescence clock on resume so time spent paused is not miscounted as
        // upstream starvation on the first getCurrentPositionUs() tick after play().
        lastHandleBufferWallMs = clockMs()
        playedSinceInnerReset = true
    }

    override fun pause() {
        val playbackStateChanged = isPlaying
        isPlaying = false
        lastHandleBufferWallMs = TIME_UNSET_MS
        overlapWetStarvationStartMs = TIME_UNSET_MS
        clearPostResumeAdvanceLatch()
        publishPendingDisableStateIfIdle()
        if (playbackStateChanged) {
            callbacks.onPlaybackActiveChanged(isPlaying = false)
        }
        super.pause()
    }

    override fun getCurrentPositionUs(sourceEnded: Boolean): Long {
        if (isPlaying && !inQuiescencePump && bypassInnerPendingBuffer == null) {
            pumpOnInputQuiescenceIfNeeded()
        }
        return super.getCurrentPositionUs(sourceEnded)
    }

    override fun handleDiscontinuity() {
        // Never reset the causal engine or dry/wet ring buffers on handleDiscontinuity():
        // Media3 invokes handleDiscontinuity() on every gapless track transition.
        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            super.handleDiscontinuity()
            return
        }
        if (currentState == SinkState.HIDDEN_PREROLL) {
            // The hidden seek already fixed its logical target anchor; a codec discontinuity
            // during pre-roll must not re-anchor subsequent input to the raw lead-in PTS.
            return
        }
        if (!remixActive && dryRing.bufferedLeadFrames == 0 && innerPendingBuffer == null) {
            lastDispatchedBoundaryFrame = maxOf(lastDispatchedBoundaryFrame, dryRing.writeCursorFrames)
            outputAnchorPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
            super.handleDiscontinuity()
        } else {
            val event = BoundaryEvent.Discontinuity(boundaryFrame = dryRing.totalWrittenFrames)
            boundaryQueue.addLast(event)
            pendingDiscontinuityForNextInput = event
        }
    }

    override fun handleBuffer(
        buffer: ByteBuffer,
        presentationTimeUs: Long,
        encodedAccessUnitCount: Int,
    ): Boolean {
        lastHandleBufferWallMs = clockMs()
        if (buffer.hasRemaining() && presentationTimeUs != C.TIME_UNSET) {
            observeOutputStreamOffsetForPcm(presentationTimeUs)
        }
        if (bypassInnerPendingBuffer != null) {
            val accepted = super.handleBuffer(buffer, bypassInnerPendingPtsUs, encodedAccessUnitCount)
            if (accepted) {
                bypassInnerPendingBuffer = null
                hasBufferedDryInInner = true
                writtenFramesSinceReset++
            } else {
                bypassInnerPendingBuffer = buffer
            }
            return accepted
        }

        applyPendingControlCommands(inHandleBuffer = true)

        // If a cross-format transition is pending, drain the previous track completely first.
        val crossTransition = pendingCrossFormatTransition
        if (crossTransition != null) {
            if (!driveCrossFormatDrain(crossTransition)) {
                return false
            }
        }

        // Claim the armed manual-seek token on the first non-empty post-flush buffer, validate that
        // the decoder really started ahead of the logical target, and drop raw pre-roll even when
        // separation is bypassing so timeline alignment can never depend on the model running.
        val effectivePtsUs = consumeHiddenPrerollForIncomingBuffer(buffer, presentationTimeUs) ?: return true

        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            val accepted = super.handleBuffer(buffer, effectivePtsUs, encodedAccessUnitCount)
            if (accepted) {
                hasBufferedDryInInner = true
                writtenFramesSinceReset++
            } else {
                bypassInnerPendingBuffer = buffer
                bypassInnerPendingPtsUs = effectivePtsUs
            }
            return accepted
        }

        val format = activeEval?.separationFormat ?: run {
            val accepted = super.handleBuffer(buffer, effectivePtsUs, encodedAccessUnitCount)
            if (!accepted) {
                bypassInnerPendingBuffer = buffer
                bypassInnerPendingPtsUs = effectivePtsUs
            }
            return accepted
        }

        // Anchor stream PTS on the very first incoming buffer or right after a queued discontinuity.
        if (buffer.hasRemaining()) {
            val disc = pendingDiscontinuityForNextInput
            if (disc != null) {
                disc.newAnchorPtsUs = effectivePtsUs
                pendingDiscontinuityForNextInput = null
            }
            if (outputAnchorPtsUs == DownstreamLatencyCalibrator.TIME_UNSET) {
                outputAnchorFrame = dryRing.totalWrittenFrames
                outputAnchorPtsUs = effectivePtsUs
            }
            // Network TTFB guard: start the 60 ms prefill budget only when first non-empty PCM arrives.
            if (currentState == SinkState.PREFILL_WET &&
                !pausedRefillActive &&
                prefillFirstFrameMs == TIME_UNSET_MS
            ) {
                prefillFirstFrameMs = clockMs()
            }
        }

        // First pump downstream output so room opens up in dryRing and wetRing.
        pumpDownstream(format)

        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            val accepted = super.handleBuffer(buffer, effectivePtsUs, encodedAccessUnitCount)
            if (accepted) {
                hasBufferedDryInInner = true
                writtenFramesSinceReset++
            } else {
                bypassInnerPendingBuffer = buffer
                bypassInnerPendingPtsUs = effectivePtsUs
            }
            return accepted
        }
        if (currentState == SinkState.DRAIN_TO_BYPASS) {
            return false
        }

        // Absorb incoming PCM into dryRing (all-or-nothing when buffer fits lead capacity).
        val incomingFrames = PcmFloatConverter.availableFrames(buffer, format)
        if (SeparationDiagnostics.enabled && !diagFirstPcmLogged && incomingFrames > 0) {
            diagFirstPcmLogged = true
            SeparationDiagnostics.event(
                "FIRST_PCM",
                "state=$currentState frames=$incomingFrames ptsUs=$effectivePtsUs " +
                    "rawPtsUs=$presentationTimeUs streamOffsetUs=${latestOutputStreamOffsetUs ?: 0L} " +
                    "buffered=${dryRing.bufferedLeadFrames} sessionReady=${workerExecutor.isSessionReady} " +
                    "enginePrepared=$enginePreparedForGeneration gen=$activeGeneration",
            )
        }
        var consumedAll = !buffer.hasRemaining()
        if (incomingFrames > 0) {
            // Why partial consumption while hidden: reaching wetAtTarget can require six engine
            // blocks (e.g. 24,576 frames @44.1 kHz) while codec buffers arrive in larger quanta
            // (FLAC 4,608 frames). All-or-nothing absorption would reject the 6th buffer when only
            // ~3,420 frames of lead space remain, starving the worker until the prefill timeout
            // falls back to audible dry PCM. Partial append fills the ring to capacity and lets
            // ExoPlayer retry the remainder once pumpDownstream advances the write cursor.
            val canAbsorb = if (currentState == SinkState.HIDDEN_PREROLL) {
                dryRing.availableAppendFrames > 0
            } else if (incomingFrames <= dryRing.leadCapacityFrames) {
                dryRing.availableAppendFrames >= incomingFrames
            } else {
                dryRing.availableAppendFrames > 0
            }
            if (canAbsorb) {
                dryRing.appendFromPcm(buffer)
                consumedAll = !buffer.hasRemaining()
            }
        }

        // Prepare and feed worker chunks if the session is hot.
        ensureEnginePreparedAndFeed(format)

        // Advance state transitions and pump downstream once more with freshly absorbed/produced audio.
        advanceStateTransitions(format)
        pumpDownstream(format)

        return consumedAll
    }

    override fun playToEndOfStream() {
        applyPendingControlCommands(inHandleBuffer = false)
        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            super.playToEndOfStream()
            return
        }

        // Idempotent across Media3's 9-11 consecutive playToEndOfStream() polling calls.
        if (!eosRequested) {
            eosRequested = true
            eosStartMs = clockMs()
            lastThrottledWallMs = TIME_UNSET_MS
            submitTrailingFramesAndEos()
        } else if (!engineEosSubmitted) {
            submitTrailingFramesAndEos()
        }

        val format = activeEval?.separationFormat
        if (format != null) {
            advanceStateTransitions(format)
            pumpDownstream(format)
            if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                super.playToEndOfStream()
                return
            }
            if (eosRequested &&
                !remixActive &&
                innerPendingBuffer == null &&
                dryRing.bufferedLeadFrames == 0
            ) {
                val firstForward = !eosForwardedToInner
                // Why keep forwarding while !super.isEnded(): Media3's DefaultAudioSink only sets
                // handledEndOfStream=true and calls audioOutput.stop() once drainToEndOfStream()
                // flushes its AudioProcessingPipeline and outputBuffer into AudioTrack. Because
                // AudioTrack is often full immediately after pumping dryRing's tail, the first
                // call can return without ending; blocking subsequent renderer polls strands
                // handledEndOfStream=false forever (AudioFlinger underrun timeout and ExoPlayer
                // stuck in STATE_READY at end of playlist). Repeat calls after inner completes
                // drainToEndOfStream() are a cheap no-op in DefaultAudioSink.
                if (firstForward || !super.isEnded()) {
                    super.playToEndOfStream()
                }
                eosForwardedToInner = true
                if (firstForward) {
                    publishPendingDisableStateIfIdle()
                }
            }
        } else if (!eosForwardedToInner || !super.isEnded()) {
            val firstForward = !eosForwardedToInner
            super.playToEndOfStream()
            eosForwardedToInner = true
            if (firstForward) {
                publishPendingDisableStateIfIdle()
            }
        }
    }

    override fun isEnded(): Boolean {
        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            return super.isEnded()
        }
        return eosForwardedToInner &&
            !remixActive &&
            innerPendingBuffer == null &&
            dryRing.bufferedLeadFrames == 0 &&
            super.isEnded()
    }

    override fun hasPendingData(): Boolean {
        if (currentState == SinkState.HIDDEN_PREROLL) {
            // Why true: DecoderAudioRenderer.isReady() is defined as audioSink.hasPendingData().
            // Returning false keeps ExoPlayer stuck in BUFFERING so it stops feeding beyond the
            // paused-prefetch quantum (~400 ms) before hiddenPrerollLeadFrames (~500 ms) is reached,
            // which stalls playback forever. dryRing really does hold pending pre-roll audio; the
            // raw clock still lags at rawSeekTarget until target-aligned PCM is written, and the
            // host wrapper masks that lag from UI/MediaSession.
            return true
        }
        if (currentState == SinkState.PREFILL_WET) {
            // Keep ExoPlayer in fast ~10 ms STATE_BUFFERING polling until paused wet refill fills
            // target duration (avoids Media3's 1000 ms paused sleep trap) or first wet block writes.
            if (pausedRefillActive && !isPlaying) {
                return false
            }
            if (writtenFramesSinceReset == 0L) {
                return false
            }
        }
        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            return super.hasPendingData()
        }
        return remixActive ||
            innerPendingBuffer != null ||
            dryRing.bufferedLeadFrames > 0 ||
            super.hasPendingData()
    }

    override fun getAudioTrackBufferSizeUs(): Long {
        val innerUs = super.getAudioTrackBufferSizeUs()
        return when (currentState) {
            SinkState.BYPASS,
            SinkState.BYPASS_UNSUPPORTED,
            -> innerUs

            SinkState.PREFILL_WET,
            SinkState.ABSORB_LEAD,
            SinkState.HIDDEN_PREROLL,
            SinkState.PRIME_DRY,
            SinkState.DRAIN_TO_BYPASS,
            -> calibrator.effectiveAudioTrackBufferSizeUs(
                innerBufferSizeUs = innerUs,
                isSteadyThrottledPhase = false,
                isTransitionPhase = true,
            )

            SinkState.RUN_WET,
            SinkState.GRACE_UNITY,
            -> calibrator.effectiveAudioTrackBufferSizeUs(
                innerBufferSizeUs = innerUs,
                isSteadyThrottledPhase = !eosRequested &&
                    pendingCrossFormatTransition == null &&
                    !awaitingPostResumeAdvance,
                isTransitionPhase = awaitingPostResumeAdvance,
            )
        }
    }

    override fun flush() {
        bypassInnerPendingBuffer = null
        bypassInnerPendingPtsUs = 0L
        applyPendingControlCommands(inHandleBuffer = false)
        super.flush()
        val previousPendingHidden = pendingHiddenPreroll
        pendingHiddenPreroll = null
        clearStreamPipelineState(preservePausedRefill = pausedRefillActive)
        // Why claim after clearing pipeline state: Media3 flushes the renderer/sink and may also
        // reset renderer seek state in either order relative to the host seek. The token is only
        // consumed on the first non-empty buffer after this flush, where decoded PTS validates
        // that the raw seek produced enough hidden lead. Preserve an unstarted token
        // across a redundant flush (e.g. Media3 double reset) unless the host canceled/re-armed it.
        val latestPendingHidden = hiddenSeekPrerollController.takeForFlush()
        pendingHiddenPreroll = when {
            latestPendingHidden != null -> {
                if (previousPendingHidden != null &&
                    previousPendingHidden.token != latestPendingHidden.token
                ) {
                    hiddenSeekPrerollController.finish(previousPendingHidden.token)
                }
                latestPendingHidden
            }
            previousPendingHidden != null &&
                hiddenSeekPrerollController.isPending(previousPendingHidden.token) -> previousPendingHidden
            else -> null
        }
        pendingHiddenPreroll?.let { request ->
            if (SeparationDiagnostics.enabled) {
                SeparationDiagnostics.event(
                    "HIDDEN_FLUSH",
                    "token=${request.token} targetUs=${request.targetPositionUs} " +
                        "rawSeekMs=${request.rawSeekTargetMs} state=$currentState " +
                        "desired=$desiredEnabled",
                )
            }
        }
        calibrator.onStreamReset()

        // If a cross-format transition was waiting for old audio to drain, apply it cleanly now.
        if (SeparationDiagnostics.enabled) {
            SeparationDiagnostics.event(
                "FLUSH",
                "state=$currentState desired=$desiredEnabled gen=$activeGeneration " +
                    "written=$writtenFramesSinceReset buffered=${dryRing.bufferedLeadFrames} " +
                    "sessionReady=${workerExecutor.isSessionReady}",
            )
        }

        val pending = pendingCrossFormatTransition
        if (pending != null) {
            pendingCrossFormatTransition = null
            cancelPendingHiddenPreroll()
            pending.outputStreamOffsetUs?.let { super.setOutputStreamOffsetUs(it) }
            super.configure(pending.evaluation.audioSinkConfig)
            calibrator.onFormatChanged()
            installActiveFormatImmediately(
                newEval = pending.evaluation,
                isNewTrack = true,
                fromCrossFormatTransition = true,
            )
            return
        }

        val eval = activeEval
        when {
            pausedRefillActive && desiredEnabled && eval?.isSupported == true -> {
                // Single paused zero-offset refill fires 3 consecutive flush() calls within ~1-9 ms;
                // remain in PREFILL_WET until wet target fills or playback resumes.
                prepareDryAndWetRingsForCurrentFormat(eval.separationFormat!!)
                transitionState(SinkState.PREFILL_WET)
            }

            currentState == SinkState.GRACE_UNITY -> {
                // Seeking during the unity-gain grace period skips prefill delay via PRIME_DRY.
                eval?.separationFormat?.let { prepareDryAndWetRingsForCurrentFormat(it) }
                transitionState(SinkState.PRIME_DRY)
            }

            currentState == SinkState.DRAIN_TO_BYPASS -> {
                val target = drainTarget
                if (target == DrainTarget.BYPASS_UNSUPPORTED && desiredEnabled) {
                    transitionState(SinkState.BYPASS_UNSUPPORTED)
                } else {
                    currentUnsupportedReason = null
                    transitionState(SinkState.BYPASS)
                }
            }

            desiredEnabled && eval != null -> {
                if (eval.isSupported) {
                    prepareDryAndWetRingsForCurrentFormat(eval.separationFormat!!)
                    transitionState(SinkState.PREFILL_WET)
                } else {
                    currentUnsupportedReason = eval.unsupportedReason
                    transitionState(SinkState.BYPASS_UNSUPPORTED)
                }
            }

            else -> {
                currentUnsupportedReason = null
                transitionState(SinkState.BYPASS)
            }
        }
    }

    override fun reset() {
        val wasPlaying = isPlaying
        isPlaying = false
        pendingRouteRecalibration.set(false)
        graceActive.set(false)
        pausedRefillActive = false
        pausedRefillPendingOnSessionReady.set(false)
        pendingCrossFormatTransition = null
        activeEval = null
        latestOutputStreamOffsetUs = null
        verifiedOutputStreamOffsetUs = null
        offsetCandidateAwaitingPcm = false
        currentUnsupportedReason = null
        cancelPendingHiddenPreroll()
        clearStreamPipelineState(preservePausedRefill = false)
        workerExecutor.releaseStreamSlots()
        calibrator.onFormatChanged()
        super.reset()
        if (wasPlaying) {
            callbacks.onPlaybackActiveChanged(isPlaying = false)
        }
        if (currentState != SinkState.BYPASS) {
            transitionState(SinkState.BYPASS)
        }
    }

    override fun release() {
        isPlaying = false
        pendingRouteRecalibration.set(false)
        graceActive.set(false)
        pausedRefillActive = false
        pausedRefillPendingOnSessionReady.set(false)
        pendingCrossFormatTransition = null
        activeEval = null
        latestOutputStreamOffsetUs = null
        verifiedOutputStreamOffsetUs = null
        offsetCandidateAwaitingPcm = false
        currentUnsupportedReason = null
        cancelPendingHiddenPreroll()
        clearStreamPipelineState(preservePausedRefill = false)
        calibrator.resetSession()
        workerExecutor.shutdownBlocking()
        currentState = SinkState.BYPASS
        currentPhase = SeparationSessionPhase.IDLE
        super.release()
        callbacks.onSinkReleased()
    }

    // -------------------------------------------------------------------------
    // Internal State Machine & Data Pumping
    // -------------------------------------------------------------------------

    private fun applyPendingControlCommands(inHandleBuffer: Boolean) {
        if (pendingRouteRecalibration.getAndSet(false) && !pausedRefillActive) {
            lastThrottledWallMs = TIME_UNSET_MS
            calibrator.onAudioRouteChanged()
        }
        if (bypassInnerPendingBuffer != null) {
            return
        }
        val cmd = pendingControlCommand.getAndSet(null) ?: return
        val eval = activeEval
        when (cmd) {
            ControlCommand.Enable -> {
                if (eval != null && !eval.isSupported) {
                    currentUnsupportedReason = eval.unsupportedReason
                    if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                        transitionState(SinkState.BYPASS_UNSUPPORTED)
                    } else {
                        beginDrainTo(DrainTarget.BYPASS_UNSUPPORTED)
                    }
                    return
                }
                currentUnsupportedReason = null
                when (currentState) {
                    SinkState.HIDDEN_PREROLL -> {
                        // Stay in hidden pre-roll; the real target boundary still decides when the
                        // first target buffer may be emitted.
                        gainMixer.setTargetGains(userTargetGains)
                        publishPhase()
                    }

                    SinkState.GRACE_UNITY -> {
                        // Re-enabled within the 15-second grace period: instant gain restore!
                        gainMixer.setTargetGains(userTargetGains)
                        transitionState(SinkState.RUN_WET)
                    }

                    SinkState.DRAIN_TO_BYPASS -> {
                        // Re-enabled before dry drain finished: resume active pipeline immediately.
                        gainMixer.setTargetGains(userTargetGains)
                        if (eval?.isSupported == true) {
                            transitionState(SinkState.PRIME_DRY)
                        }
                    }

                    SinkState.BYPASS,
                    SinkState.BYPASS_UNSUPPORTED,
                    -> {
                        val format = eval?.separationFormat ?: return
                        prepareDryAndWetRingsForCurrentFormat(format)
                        gainMixer.snapToGains(userTargetGains)
                        if (pausedRefillActive) {
                            transitionState(SinkState.PREFILL_WET)
                        } else if (inHandleBuffer && hasBufferedDryInInner) {
                            // Mid-playback enable: keep AudioTrack playing existing dry audio while
                            // bursting lead frames into dryRing without flushing.
                            absorbLeadStartMs = clockMs()
                            transitionState(SinkState.ABSORB_LEAD)
                        } else {
                            transitionState(SinkState.PREFILL_WET)
                        }
                    }

                    SinkState.PREFILL_WET,
                    SinkState.ABSORB_LEAD,
                    SinkState.PRIME_DRY,
                    SinkState.RUN_WET,
                    -> {
                        val sessionRestarted = activeGeneration != workerExecutor.currentGeneration() ||
                            preparedSessionVersion != sessionReadyVersion.get()
                        if (sessionRestarted && !workerExecutor.isSessionReady) {
                            enginePreparedForGeneration = false
                            transitionState(SinkState.PRIME_DRY)
                        } else {
                            gainMixer.setTargetGains(userTargetGains)
                            publishPhase()
                        }
                    }
                }
            }

            ControlCommand.ManualDisable -> {
                pausedRefillActive = false
                when (currentState) {
                    SinkState.BYPASS -> Unit
                    SinkState.BYPASS_UNSUPPORTED -> {
                        currentUnsupportedReason = null
                        workerExecutor.releaseSessionNow()
                        transitionState(SinkState.BYPASS)
                    }

                    SinkState.RUN_WET -> {
                        gainMixer.setTargetGains(SourceSeparationMixCurve.UNITY_GAINS)
                        transitionState(SinkState.GRACE_UNITY)
                    }

                    SinkState.PREFILL_WET,
                    SinkState.ABSORB_LEAD,
                    SinkState.PRIME_DRY,
                    -> {
                        gainMixer.setTargetGains(SourceSeparationMixCurve.UNITY_GAINS)
                        transitionState(SinkState.GRACE_UNITY)
                    }

                    SinkState.HIDDEN_PREROLL -> {
                        // Keep discarding real pre-roll first; advanceStateTransitions() skips to
                        // the target boundary and then starts the normal dry drain.
                        gainMixer.setTargetGains(SourceSeparationMixCurve.UNITY_GAINS)
                        hiddenPrerollDeferredDrainTarget = DrainTarget.BYPASS
                    }

                    SinkState.GRACE_UNITY -> Unit
                    SinkState.DRAIN_TO_BYPASS -> Unit
                }
            }

            ControlCommand.GraceExpired -> {
                if (desiredEnabled) return
                graceActive.set(false)
                pausedRefillActive = false
                currentUnsupportedReason = null
                if (currentState == SinkState.HIDDEN_PREROLL) {
                    hiddenPrerollDeferredDrainTarget = DrainTarget.BYPASS
                    return
                }
                if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                    calibrator.resetSession()
                    transitionState(SinkState.BYPASS)
                } else {
                    beginDrainTo(DrainTarget.BYPASS)
                }
            }

            ControlCommand.ForceDisable -> {
                graceActive.set(false)
                pausedRefillActive = false
                currentUnsupportedReason = null
                if (currentState == SinkState.HIDDEN_PREROLL) {
                    hiddenPrerollDeferredDrainTarget = DrainTarget.BYPASS
                    workerExecutor.releaseSessionNow()
                    return
                }
                if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                    calibrator.resetSession()
                    transitionState(SinkState.BYPASS)
                } else {
                    beginDrainTo(DrainTarget.BYPASS)
                }
            }

            is ControlCommand.FormatRejected -> {
                if (cmd.generation != activeGeneration || !desiredEnabled) return
                pausedRefillActive = false
                currentUnsupportedReason = cmd.unsupportedReason
                if (!cmd.alreadyNotified) {
                    callbacks.onUnsupportedTrackBypassed(
                        reason = cmd.unsupportedReason,
                        trigger = UnsupportedNoticeTrigger.TRACK_CHANGED_TO_UNSUPPORTED,
                    )
                }
                if (currentState == SinkState.HIDDEN_PREROLL) {
                    hiddenPrerollDeferredDrainTarget = DrainTarget.BYPASS_UNSUPPORTED
                    return
                }
                if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                    transitionState(SinkState.BYPASS_UNSUPPORTED)
                } else {
                    beginDrainTo(DrainTarget.BYPASS_UNSUPPORTED)
                }
            }
        }
    }

    private fun beginDrainTo(target: DrainTarget) {
        drainTarget = target
        lastThrottledWallMs = TIME_UNSET_MS
        workerExecutor.invalidateGeneration()
        enginePreparedForGeneration = false
        if (!remixActive && dryRing.bufferedLeadFrames == 0 && innerPendingBuffer == null) {
            completeDrainToBypass()
        } else {
            transitionState(SinkState.DRAIN_TO_BYPASS)
        }
    }

    private fun completeDrainToBypass() {
        val target = drainTarget
        boundaryQueue.clear()
        pendingDiscontinuityForNextInput = null
        dryRing.reset()
        remixActive = false
        remixNextFrame = 0L
        remixTargetEndFrame = 0L
        remixPendingTrimPrefixFrames = 0
        innerPendingIsRemix = false
        innerPendingRemixTrimFrames = 0
        lastDispatchedBoundaryFrame = 0L
        lastInnerWrittenWasWet = false
        lastInnerWrittenGains = null
        if (writtenFramesSinceReset > 0L) {
            hasBufferedDryInInner = true
        }
        outputAnchorFrame = 0L
        outputAnchorPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        firstWrittenPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        lastWrittenEndPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        eosRequested = false
        eosForwardedToInner = false
        engineEosSubmitted = false
        prefillFirstFrameMs = TIME_UNSET_MS
        absorbLeadStartMs = TIME_UNSET_MS
        lastThrottledWallMs = TIME_UNSET_MS
        lastHandleBufferWallMs = TIME_UNSET_MS
        lastWetUnderrunMarkedMs = TIME_UNSET_MS
        overlapWetStarvationStartMs = TIME_UNSET_MS
        resumeWetWithRampAfterDryFallback = false
        clearPostResumeAdvanceLatch()
        if (target == DrainTarget.BYPASS_UNSUPPORTED && desiredEnabled) {
            transitionState(SinkState.BYPASS_UNSUPPORTED)
        } else {
            graceActive.set(false)
            currentUnsupportedReason = null
            calibrator.resetSession()
            transitionState(SinkState.BYPASS)
        }
    }

    private fun driveCrossFormatDrain(transition: PendingCrossFormatTransition): Boolean {
        val format = activeEval?.separationFormat
        if (format != null) {
            if (!engineEosSubmitted) {
                submitTrailingFramesAndEos()
            }
            advanceStateTransitions(format)
            pumpDownstream(format)
            if (remixActive || innerPendingBuffer != null || dryRing.bufferedLeadFrames > 0) {
                return false
            }
        }
        pendingCrossFormatTransition = null
        transition.outputStreamOffsetUs?.let { super.setOutputStreamOffsetUs(it) }
        super.configure(transition.evaluation.audioSinkConfig)
        calibrator.onFormatChanged()
        clearStreamPipelineState(preservePausedRefill = false)
        installActiveFormatImmediately(
            newEval = transition.evaluation,
            isNewTrack = true,
            fromCrossFormatTransition = true,
        )
        return true
    }

    private fun installActiveFormatImmediately(
        newEval: FormatEvaluation,
        isNewTrack: Boolean,
        fromCrossFormatTransition: Boolean,
    ) {
        activeEval = newEval
        val format = newEval.separationFormat
        if (!desiredEnabled && currentState != SinkState.GRACE_UNITY) {
            currentUnsupportedReason = null
            transitionState(SinkState.BYPASS)
            return
        }

        if (!newEval.isSupported || format == null) {
            currentUnsupportedReason = newEval.unsupportedReason
            val wasAlreadyBypassUnsupportedSameTrack =
                currentState == SinkState.BYPASS_UNSUPPORTED && !isNewTrack
            transitionState(SinkState.BYPASS_UNSUPPORTED)
            if (desiredEnabled && !wasAlreadyBypassUnsupportedSameTrack) {
                newEval.unsupportedReason?.let { reason ->
                    callbacks.onUnsupportedTrackBypassed(
                        reason = reason,
                        trigger = UnsupportedNoticeTrigger.TRACK_CHANGED_TO_UNSUPPORTED,
                    )
                }
            }
            return
        }

        currentUnsupportedReason = null
        prepareDryAndWetRingsForCurrentFormat(format)
        if (currentState == SinkState.GRACE_UNITY || (!desiredEnabled && fromCrossFormatTransition)) {
            gainMixer.snapToGains(SourceSeparationMixCurve.UNITY_GAINS)
            transitionState(SinkState.PRIME_DRY)
        } else {
            gainMixer.snapToGains(userTargetGains)
            workerExecutor.ensureSessionStarted()
            transitionState(SinkState.PREFILL_WET)
        }
    }

    private fun prepareDryAndWetRingsForCurrentFormat(format: SeparationAudioFormat) {
        diagFirstPcmLogged = false
        diagChunkSubmitsLogged = 0
        diagOutputChunksLogged = 0
        diagDryFramesSinceReset = 0L
        diagWetCaughtUpLogged = false
        dryRing.configure(
            format = format,
            replayTailFrames = DryHistoryRingBuffer.defaultReplayTailFrames(format.sampleRateHz),
        )
        val gen = workerExecutor.invalidateGeneration()
        activeGeneration = gen
        wetStemRingBuffer.configure(
            channelCount = format.channelCount,
            capacityFrames = WetStemRingBuffer.defaultCapacityFrames(format.sampleRateHz),
            generation = gen,
            startFrame = 0L,
            retainedTailFrames = WetStemRingBuffer.defaultRetainedTailFrames(format.sampleRateHz),
        )
        gainMixer.configure(
            format = format,
            initialGains = if (currentState == SinkState.GRACE_UNITY || !desiredEnabled) {
                SourceSeparationMixCurve.UNITY_GAINS
            } else {
                userTargetGains
            },
        )
        enginePreparedForGeneration = false
        engineSubmittedCursor = 0L
        engineEosSubmitted = false
        workerEosCompletedGeneration = -1L
        prefillFirstFrameMs = TIME_UNSET_MS
    }

    private fun ensureEnginePreparedAndFeed(format: SeparationAudioFormat) {
        if (currentState == SinkState.DRAIN_TO_BYPASS ||
            currentState == SinkState.BYPASS ||
            currentState == SinkState.BYPASS_UNSUPPORTED
        ) {
            return
        }
        if (!workerExecutor.isSessionReady) return

        val ch = format.channelCount
        val currentSessionVer = sessionReadyVersion.get()
        val needsPrepare = !enginePreparedForGeneration ||
            activeGeneration != workerExecutor.currentGeneration() ||
            preparedSessionVersion != currentSessionVer
        if (needsPrepare) {
            // Anchor inference at current writeCursor W (0 on fresh stream, or live W after cold load / ABSORB_LEAD).
            val anchorFrame = dryRing.writeCursorFrames
            val gen = workerExecutor.invalidateGeneration()
            activeGeneration = gen
            wetStemRingBuffer.resetForGeneration(gen, startFrame = anchorFrame)

            var historyBuf: FloatArray? = null
            var historyFrames = 0
            if (anchorFrame > 0L && dryRing.historyFrames > 0) {
                val borrowed = workerExecutor.acquireInputBuffer(dryRing.historyFrames * ch)
                val copied = dryRing.copyHistoryEndingAt(anchorFrame, borrowed, dryRing.historyFrames)
                if (copied > 0) {
                    historyBuf = borrowed
                    historyFrames = copied
                } else {
                    workerExecutor.recycleInputBuffer(borrowed)
                }
            }

            if (workerExecutor.submitPrepareStream(gen, format, historyBuf, historyFrames)) {
                enginePreparedForGeneration = true
                preparedSessionVersion = currentSessionVer
                engineSubmittedCursor = anchorFrame
                engineEosSubmitted = false
                workerEosCompletedGeneration = -1L
                if (SeparationDiagnostics.enabled) {
                    SeparationDiagnostics.event(
                        "PREPARE_SUBMIT",
                        "gen=$gen anchorFrame=$anchorFrame historyFrames=$historyFrames " +
                            "sr=${format.sampleRateHz} ch=${format.channelCount} " +
                            "sessionReady=${workerExecutor.isSessionReady}",
                    )
                }
            }
        }

        if (!enginePreparedForGeneration || engineEosSubmitted) return

        val chunkFrames = sourceChunkFramesForRate(format.sampleRateHz)
        while (dryRing.totalWrittenFrames - engineSubmittedCursor >= chunkFrames.toLong()) {
            val buf = workerExecutor.acquireInputBuffer(chunkFrames * ch)
            val copied = dryRing.copyRange(engineSubmittedCursor, chunkFrames, buf)
            if (!copied) {
                workerExecutor.recycleInputBuffer(buf)
                break
            }
            if (workerExecutor.submitProcessChunk(activeGeneration, buf, chunkFrames, playbackSpeed)) {
                engineSubmittedCursor += chunkFrames.toLong()
                if (SeparationDiagnostics.enabled && diagChunkSubmitsLogged < 4) {
                    diagChunkSubmitsLogged++
                    SeparationDiagnostics.event(
                        "CHUNK_SUBMIT",
                        "gen=$activeGeneration #$diagChunkSubmitsLogged cursor=$engineSubmittedCursor " +
                            "frames=$chunkFrames buffered=${dryRing.bufferedLeadFrames}",
                    )
                }
            } else {
                break
            }
        }
    }

    private fun submitTrailingFramesAndEos() {
        val format = activeEval?.separationFormat ?: return
        if (!workerExecutor.isSessionReady) return
        ensureEnginePreparedAndFeed(format)
        if (!enginePreparedForGeneration || engineEosSubmitted) return

        val remaining = (dryRing.totalWrittenFrames - engineSubmittedCursor).toInt()
        if (remaining > 0) {
            val buf = workerExecutor.acquireInputBuffer(remaining * format.channelCount)
            if (dryRing.copyRange(engineSubmittedCursor, remaining, buf)) {
                if (workerExecutor.submitProcessChunk(activeGeneration, buf, remaining, playbackSpeed)) {
                    engineSubmittedCursor += remaining.toLong()
                }
            } else {
                workerExecutor.recycleInputBuffer(buf)
            }
        }
        if (workerExecutor.submitDrainEos(activeGeneration, playbackSpeed)) {
            engineEosSubmitted = true
        }
    }

    private fun advanceStateTransitions(format: SeparationAudioFormat) {
        val w = dryRing.writeCursorFrames
        val availableWet = if (enginePreparedForGeneration) {
            wetStemRingBuffer.availableFramesFrom(activeGeneration, w)
        } else {
            0
        }

        when (currentState) {
            SinkState.PREFILL_WET -> {
                if (pausedRefillActive && !isPlaying) {
                    // Stay in PREFILL_WET until paused wet buffer fills target duration (checked after pumping).
                    return
                }
                if (availableWet > 0) {
                    gainMixer.snapToGains(userTargetGains)
                    transitionState(SinkState.RUN_WET)
                    return
                }
                // Bounded 60 ms prefill budget measured from first non-empty handleBuffer() (TTFB-safe).
                if (prefillFirstFrameMs != TIME_UNSET_MS && (clockMs() - prefillFirstFrameMs) >= prefillMaxMs) {
                    transitionState(SinkState.PRIME_DRY)
                }
            }

            SinkState.ABSORB_LEAD -> {
                val isDrainingEos = eosRequested || pendingCrossFormatTransition != null
                val targetLead = targetLeadFramesForRate(format.sampleRateHz)
                if (availableWet > 0 && (dryRing.bufferedLeadFrames >= targetLead / 2 || isDrainingEos)) {
                    gainMixer.snapToGains(userTargetGains)
                    transitionState(SinkState.RUN_WET)
                    return
                }
                val waitedMs = if (absorbLeadStartMs == TIME_UNSET_MS) 0L else (clockMs() - absorbLeadStartMs)
                if (waitedMs >= absorbLeadWaitMaxMs) {
                    transitionState(if (availableWet > 0) SinkState.RUN_WET else SinkState.PRIME_DRY)
                }
            }

            SinkState.HIDDEN_PREROLL -> {
                val target = hiddenPrerollLeadFrames
                if (target <= 0L) return
                if (dryRing.totalWrittenFrames < target) {
                    // Seeking at/past the stream end can leave fewer decoded frames than the
                    // logical target. EOS means no further input can arrive, so finish at the
                    // actual decoded boundary and forward EOS instead of waiting forever.
                    if (eosRequested) {
                        val deferredDrain = hiddenPrerollDeferredDrainTarget
                        if (deferredDrain != null) {
                            finishHiddenPrerollToTarget(
                                format = format,
                                nextState = null,
                                reason = "eos_short",
                            )
                            beginDrainTo(deferredDrain)
                        } else {
                            finishHiddenPrerollToTarget(
                                format = format,
                                nextState = if (desiredEnabled) SinkState.PRIME_DRY else SinkState.GRACE_UNITY,
                                reason = "eos_short",
                            )
                        }
                    }
                    return
                }
                if (hiddenPrerollTargetInputMs == TIME_UNSET_MS) {
                    hiddenPrerollTargetInputMs = clockMs()
                }
                val wetAtTarget = if (enginePreparedForGeneration) {
                    wetStemRingBuffer.availableFramesFrom(activeGeneration, target)
                } else {
                    0
                }
                val deferredDrain = hiddenPrerollDeferredDrainTarget
                val isDrainingEos = eosRequested || pendingCrossFormatTransition != null
                val waitedAfterTargetMs = clockMs() - hiddenPrerollTargetInputMs
                // Why a larger hidden budget: unlike cold prefill (one block), hidden pre-roll may
                // have to finish six queued blocks (~40-70 ms of worker time on device) before wet
                // exists at leadFrames; the generic 60 ms budget otherwise races and falls back to
                // PRIME_DRY, leaking an audible dry segment right after every seek.
                val hiddenPrefillMaxMs = maxOf(prefillMaxMs, HIDDEN_PREFILL_MAX_MS)
                val prefillTimedOut = isPlaying && waitedAfterTargetMs >= hiddenPrefillMaxMs
                val eosTimedOut = eosRequested && (clockMs() - eosStartMs) >= eosHardTimeoutMs
                when {
                    deferredDrain != null -> {
                        finishHiddenPrerollToTarget(
                            format = format,
                            nextState = null,
                            reason = "deferred_drain_${deferredDrain.name.lowercase()}",
                        )
                        beginDrainTo(deferredDrain)
                    }

                    wetAtTarget > 0 && desiredEnabled && activeEval?.isSupported == true -> {
                        finishHiddenPrerollToTarget(
                            format = format,
                            nextState = SinkState.RUN_WET,
                            reason = "wet_ready",
                        )
                    }

                    prefillTimedOut -> {
                        finishHiddenPrerollToTarget(
                            format = format,
                            nextState = if (desiredEnabled) SinkState.PRIME_DRY else SinkState.GRACE_UNITY,
                            reason = "prefill_timeout",
                        )
                    }

                    isDrainingEos && eosTimedOut -> {
                        finishHiddenPrerollToTarget(
                            format = format,
                            nextState = if (desiredEnabled) SinkState.PRIME_DRY else SinkState.GRACE_UNITY,
                            reason = "eos_timeout",
                        )
                    }
                }
            }

            SinkState.PRIME_DRY -> {
                // Switch at exact frame W once wet frames cover W with at least half a block headroom
                // (or full remaining tail at EOS / cross-format drain).
                val isDrainingEos = eosRequested || pendingCrossFormatTransition != null
                val minSwitchHeadroom = maxOf(1, sourceChunkFramesForRate(format.sampleRateHz) / 2)
                val eosReady = isDrainingEos && availableWet >= dryRing.bufferedLeadFrames && availableWet > 0
                if (availableWet >= minSwitchHeadroom || eosReady) {
                    val targetState = if (desiredEnabled) SinkState.RUN_WET else SinkState.GRACE_UNITY
                    if (targetState == SinkState.GRACE_UNITY) {
                        gainMixer.snapToGains(SourceSeparationMixCurve.UNITY_GAINS)
                    } else if (resumeWetWithRampAfterDryFallback) {
                        // PRIME_DRY emitted unmodified dry PCM (equivalent to unity gains) while
                        // wet frames caught up during overlap starvation; ramp back to avoid a step.
                        gainMixer.snapToGains(SourceSeparationMixCurve.UNITY_GAINS)
                        gainMixer.setTargetGains(userTargetGains)
                    } else {
                        gainMixer.snapToGains(userTargetGains)
                    }
                    transitionState(targetState)
                }
            }

            SinkState.RUN_WET -> {
                gainMixer.setTargetGains(userTargetGains)
            }

            SinkState.GRACE_UNITY -> {
                gainMixer.setTargetGains(SourceSeparationMixCurve.UNITY_GAINS)
            }

            SinkState.DRAIN_TO_BYPASS,
            SinkState.BYPASS,
            SinkState.BYPASS_UNSUPPORTED,
            -> Unit
        }
    }

    private fun pumpDownstream(format: SeparationAudioFormat) {
        if (currentState == SinkState.HIDDEN_PREROLL) return
        val sr = format.sampleRateHz

        while (true) {
            // 1. Always retry exact innerPendingBuffer reference before allocating or overwriting.
            val pending = innerPendingBuffer
            if (pending != null) {
                val accepted = super.handleBuffer(pending, innerPendingPtsUs, 1)
                if (!accepted) {
                    recordInnerBufferFull()
                    return
                }
                if (innerPendingIsRemix) {
                    if (innerPendingRemixTrimFrames > 0) {
                        remixPendingTrimPrefixFrames =
                            (remixPendingTrimPrefixFrames - innerPendingRemixTrimFrames).coerceAtLeast(0)
                    } else {
                        onRemixChunkAccepted(
                            frameCount = innerPendingFrameCount,
                            ptsUs = innerPendingPtsUs,
                            sampleRateHz = sr,
                            wasDry = innerPendingWasDry,
                        )
                    }
                    innerPendingBuffer = null
                    innerPendingFrameCount = 0
                    innerPendingIsRemix = false
                    innerPendingRemixTrimFrames = 0
                    if (remixActive && remixPendingTrimPrefixFrames == 0 && remixNextFrame >= remixTargetEndFrame) {
                        remixActive = false
                    }
                } else {
                    onInnerChunkAccepted(
                        frameCount = innerPendingFrameCount,
                        ptsUs = innerPendingPtsUs,
                        sampleRateHz = sr,
                        wasDry = innerPendingWasDry,
                    )
                    innerPendingBuffer = null
                    innerPendingFrameCount = 0
                }
            }

            // 1.5. Finish any backpressured play()-time in-memory inner remix before resuming writeCursor W.
            if (remixActive) {
                if (!pumpRemixToInner(format)) {
                    return
                }
            }

            // 2. Execute any track-boundary events aligned to the current writeCursor.
            dispatchDueBoundaries()

            // 3. Complete DRAIN_TO_BYPASS once all buffered dry frames are written.
            if (currentState == SinkState.DRAIN_TO_BYPASS) {
                if (dryRing.bufferedLeadFrames == 0) {
                    completeDrainToBypass()
                    return
                }
                val toWrite = clampFramesToNextBoundary(
                    minOf(dryRing.bufferedLeadFrames, MAX_OUT_CHUNK_FRAMES),
                )
                if (toWrite <= 0) return
                if (!writeDryChunkToInner(format, toWrite)) return
                continue
            }

            val leadFrames = dryRing.bufferedLeadFrames
            if (leadFrames <= 0) return

            val isDrainingEos = eosRequested || pendingCrossFormatTransition != null
            val eosTimedOut = isDrainingEos &&
                ((eosRequested && (clockMs() - eosStartMs) >= eosHardTimeoutMs) ||
                    (pendingCrossFormatTransition != null &&
                        (clockMs() - pendingCrossFormatTransition!!.eosStartMs) >= eosHardTimeoutMs))

            // 4. EOS hard timeout guard: flush remaining dry frames from ANY state so track end never hangs.
            if (eosTimedOut) {
                lastThrottledWallMs = TIME_UNSET_MS
                val toWrite = clampFramesToNextBoundary(minOf(leadFrames, MAX_OUT_CHUNK_FRAMES))
                if (toWrite <= 0) return
                if (!writeDryChunkToInner(format, toWrite)) return
                continue
            }

            // 5. Do not emit audio during ABSORB_LEAD or playing PREFILL_WET before Block 0 arrives.
            if (currentState == SinkState.ABSORB_LEAD) return
            if (currentState == SinkState.PREFILL_WET && !pausedRefillActive) return

            // 6. Paused zero-offset refill inside PREFILL_WET: write wet audio without throttling
            //    until paused target duration fills (or inner becomes physically full).
            if (currentState == SinkState.PREFILL_WET && pausedRefillActive) {
                val w = dryRing.writeCursorFrames
                val availWet = if (enginePreparedForGeneration) {
                    wetStemRingBuffer.availableFramesFrom(activeGeneration, w)
                } else {
                    0
                }
                if (availWet <= 0) return
                if (pausedRefillWrittenFrames == 0L) {
                    gainMixer.snapToGains(userTargetGains)
                }
                val toWrite = clampFramesToNextBoundary(minOf(availWet, leadFrames, MAX_OUT_CHUNK_FRAMES))
                if (toWrite <= 0) return
                val accepted = writeWetChunkToInner(format, toWrite)
                if (!accepted) {
                    // Inner AudioTrack is physically full with separated wet audio -> refill complete!
                    if (pausedRefillWrittenFrames > 0L) {
                        completePausedRefill()
                    }
                    return
                }
                val innerBufUs = super.getAudioTrackBufferSizeUs().takeIf { it > 0L } ?: pausedRefillTargetUs
                val targetUs = minOf(pausedRefillTargetUs, innerBufUs)
                if (framesToDurationUs(pausedRefillWrittenFrames, sr) >= targetUs ||
                    (eosRequested && dryRing.bufferedLeadFrames == 0)
                ) {
                    completePausedRefill()
                    return
                }
                continue
            }

            // 7. PRIME_DRY: unthrottled dry fallback while preserving lead headroom once the session
            //    is hot so the causal engine reliably overtakes writeCursor into RUN_WET.
            if (currentState == SinkState.PRIME_DRY) {
                lastThrottledWallMs = TIME_UNSET_MS
                val writableLead = if (!isDrainingEos && workerExecutor.isSessionReady && writtenFramesSinceReset > 0L) {
                    (leadFrames - targetLeadFramesForRate(sr)).coerceAtLeast(0)
                } else {
                    leadFrames
                }
                val toWrite = clampFramesToNextBoundary(minOf(writableLead, MAX_OUT_CHUNK_FRAMES))
                if (toWrite <= 0) return
                if (!writeDryChunkToInner(format, toWrite)) return
                advanceStateTransitions(format)
                continue
            }

            // 8. Steady-state RUN_WET / GRACE_UNITY: apply calibrated soft-queue throttle.
            if (!isDrainingEos && shouldThrottleSteadyWrite()) {
                lastThrottledWallMs = clockMs()
                return
            }

            val w = dryRing.writeCursorFrames
            val availWet = if (enginePreparedForGeneration) {
                wetStemRingBuffer.availableFramesFrom(activeGeneration, w)
            } else {
                0
            }

            if (availWet <= 0) {
                // Upstream starvation guard: only count wet starvation when dryRing still holds
                // substantial unconsumed frames (proving upstream is not stalled by a slow network).
                val minInputForOverload = sourceChunkFramesForRate(sr)
                if (!isDrainingEos &&
                    leadFrames >= minInputForOverload &&
                    workerExecutor.isSessionReady
                ) {
                    val now = clockMs()
                    if (isOverloadAutoDisableSuppressed()) {
                        // Why suppress auto-disable and fall back to dry audio during a multi-deck
                        // crossfade and its short post-overlap grace window: overlapping decks share
                        // one worker thread (plus dual decoding and optional tempo sync), so weaker
                        // devices that run steady-state single-deck separation fine can briefly fall
                        // behind. Briefly leaking dry PCM keeps playback glitch-free without permanently
                        // shutting separation off; PRIME_DRY resumes RUN_WET once wet frames catch up.
                        if (shouldFallbackToDryForOverlapStarvation(now)) {
                            overlapWetStarvationStartMs = TIME_UNSET_MS
                            overloadTracker.clearOverloadStreaks()
                            callbacks.onOverlapContention()
                            if (!desiredEnabled && !graceActive.get()) {
                                beginDrainTo(DrainTarget.BYPASS)
                                continue
                            }
                            resumeWetWithRampAfterDryFallback = true
                            transitionState(SinkState.PRIME_DRY)
                            continue
                        }
                        if (overloadTracker.isWarmupComplete) {
                            val blockIntervalMs = SeparationOverloadTracker.effectiveBlockBudgetMs(playbackSpeed).toLong()
                            if (lastWetUnderrunMarkedMs == TIME_UNSET_MS || (now - lastWetUnderrunMarkedMs) >= blockIntervalMs) {
                                lastWetUnderrunMarkedMs = now
                                if (overloadTracker.recordWetUnderrun(playbackSpeed)) {
                                    overloadTracker.clearOverloadStreaks()
                                    callbacks.onOverlapContention()
                                    if (!desiredEnabled && !graceActive.get()) {
                                        beginDrainTo(DrainTarget.BYPASS)
                                        continue
                                    }
                                }
                            }
                        }
                    } else {
                        overlapWetStarvationStartMs = TIME_UNSET_MS
                        if (overloadTracker.isWarmupComplete) {
                            val blockIntervalMs = SeparationOverloadTracker.effectiveBlockBudgetMs(playbackSpeed).toLong()
                            if (lastWetUnderrunMarkedMs == TIME_UNSET_MS || (now - lastWetUnderrunMarkedMs) >= blockIntervalMs) {
                                lastWetUnderrunMarkedMs = now
                                val triggered = overloadTracker.recordWetUnderrun(playbackSpeed)
                                if (triggered) {
                                    val count = overloadTracker.consecutiveOverloadCount
                                    val budgetMs = overloadTracker.lastEffectiveBudgetMs
                                    desiredEnabled = false
                                    graceActive.set(false)
                                    pausedRefillPendingOnSessionReady.set(false)
                                    pausedRefillActive = false
                                    workerExecutor.releaseSessionNow()
                                    callbacks.onOverloadDetected(
                                        consecutiveCount = count,
                                        lastElapsedMs = budgetMs,
                                        effectiveBudgetMs = budgetMs,
                                    )
                                    beginDrainTo(DrainTarget.BYPASS)
                                    continue
                                }
                            }
                        }
                    }
                } else {
                    overlapWetStarvationStartMs = TIME_UNSET_MS
                }
                return
            }

            val toWrite = clampFramesToNextBoundary(minOf(availWet, leadFrames, MAX_OUT_CHUNK_FRAMES))
            if (toWrite <= 0) return
            if (!writeWetChunkToInner(format, toWrite)) return
        }
    }

    /**
     * Re-mixes unplayed frames `[F_play, W)` directly in memory and feeds them into a freshly
     * flushed `inner` sink inside [play] (before `super.play()` starts hardware audio output).
     *
     * Why inner-only flush instead of TrackSelector re-selection: avoids re-decoding, avoids
     * resetting `CausalStreamingSeparationEngine` recurrent caches (zero re-warming), preserves
     * `audioSessionId`, and eliminates 150–500 ms of stale old-blend or disabled wet audio on resume.
     */
    private fun performPausedInnerRemixBeforePlay(): Boolean {
        val eval = activeEval ?: return false
        val format = eval.separationFormat ?: return false
        if (skipSilenceEnabled || eosForwardedToInner || pendingCrossFormatTransition != null) {
            return false
        }
        if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
            return false
        }

        val w = dryRing.writeCursorFrames
        if (w <= outputAnchorFrame) return false

        val innerPosUs = normalizedInnerPositionUs()
        val fPlay: Long = when {
            innerPosUs != DownstreamLatencyCalibrator.TIME_UNSET &&
                outputAnchorPtsUs != DownstreamLatencyCalibrator.TIME_UNSET -> {
                // If a gapless boundary was already dispatched and hardware is still playing audio
                // prior to the new track's PTS anchor, do not flush across the boundary.
                if (lastDispatchedBoundaryFrame > 0L && innerPosUs < outputAnchorPtsUs) {
                    return false
                }
                // Bail out if inner's reported clock is in a different domain beyond what was written.
                if (lastWrittenEndPtsUs != DownstreamLatencyCalibrator.TIME_UNSET &&
                    innerPosUs > lastWrittenEndPtsUs + MAX_INNER_POS_AHEAD_TOLERANCE_US
                ) {
                    return false
                }
                val deltaUs = (innerPosUs - outputAnchorPtsUs).coerceAtLeast(0L)
                outputAnchorFrame + durationUsToFrames(deltaUs, format.sampleRateHz)
            }

            !playedSinceInnerReset -> outputAnchorFrame
            else -> return false
        }

        val targetWet = desiredEnabled && eval.isSupported
        val targetSource = if (targetWet) RemixSource.WET_STEMS else RemixSource.DRY_PCM

        // If hardware already played all frames up to W, there is no stale audio to flush;
        // snap gains immediately so frame W starts with the new ratio on the first sample.
        if (fPlay >= w) {
            gainMixer.snapToGains(
                if (targetWet) userTargetGains else SourceSeparationMixCurve.UNITY_GAINS,
            )
            applyPendingControlCommands(inHandleBuffer = false)
            if (currentState == SinkState.DRAIN_TO_BYPASS) {
                pumpDownstream(format)
            }
            return false
        }

        // Never rewind across an already-dispatched gapless track boundary.
        if (fPlay < lastDispatchedBoundaryFrame) {
            return false
        }

        val hasData = when (targetSource) {
            RemixSource.WET_STEMS ->
                enginePreparedForGeneration && wetStemRingBuffer.hasRetainedRange(activeGeneration, fPlay, w)

            RemixSource.DRY_PCM ->
                dryRing.hasRetainedRange(fPlay, w)
        }
        if (!hasData) {
            return false
        }

        // Compensate for DefaultAudioSink's TrimmingAudioProcessor re-arming encoderDelay on flush().
        val rawEncoderDelay = eval.audioSinkConfig.format.encoderDelay
        val trimPrefixFrames = if (rawEncoderDelay > 0 && rawEncoderDelay != Format.NO_VALUE) {
            rawEncoderDelay
        } else {
            0
        }
        if (trimPrefixFrames > MAX_ENCODER_DELAY_COMPENSATION_FRAMES) {
            return false
        }

        // Flush only downstream DefaultAudioSink/AudioTrack while keeping causal engine & rings intact.
        bypassInnerPendingBuffer = null
        innerPendingBuffer = null
        innerPendingFrameCount = 0
        innerPendingIsRemix = false
        innerPendingRemixTrimFrames = 0

        super.flush()
        playedSinceInnerReset = false
        clearPostResumeAdvanceLatch()
        calibrator.onStreamReset()
        lastThrottledWallMs = TIME_UNSET_MS

        gainMixer.snapToGains(
            if (targetSource == RemixSource.WET_STEMS) {
                userTargetGains
            } else {
                SourceSeparationMixCurve.UNITY_GAINS
            },
        )

        val startPtsUs = computeOutPtsUs(fPlay, format.sampleRateHz)
        remixActive = true
        remixSource = targetSource
        remixNextFrame = fPlay
        remixTargetEndFrame = w
        remixPendingTrimPrefixFrames = trimPrefixFrames
        remixTrimPtsUs = startPtsUs
        firstWrittenPtsUs = startPtsUs
        lastWrittenEndPtsUs = startPtsUs

        pumpRemixToInner(format)

        // Synchronize state machine (GRACE_UNITY / DRAIN_TO_BYPASS / BYPASS / RUN_WET) with remixed inner.
        // Do not eagerly pump unwritten lead frames ahead of W here: [fPlay, w) has already been
        // written to inner, and any remaining DRAIN_TO_BYPASS lead frames will drain on the next
        // handleBuffer() or via the quiescence pump in getCurrentPositionUs() if input stopped.
        applyPendingControlCommands(inHandleBuffer = false)
        return true
    }

    private fun pumpRemixToInner(format: SeparationAudioFormat): Boolean {
        val sr = format.sampleRateHz
        val ch = format.channelCount

        while (remixPendingTrimPrefixFrames > 0) {
            val trimChunk = minOf(remixPendingTrimPrefixFrames, MAX_OUT_CHUNK_FRAMES)
            val requiredFloats = trimChunk * ch
            if (trimZeroScratch.size < requiredFloats) {
                trimZeroScratch = FloatArray(requiredFloats)
            }
            val outBuf = prepareOutputByteBuffer(trimChunk * format.frameSizeBytes)
            PcmFloatConverter.floatToPcm(
                source = trimZeroScratch,
                sourceOffset = 0,
                dest = outBuf,
                frameCount = trimChunk,
                channelCount = ch,
                encoding = format.encoding,
            )
            outBuf.flip()

            innerPendingBuffer = outBuf
            innerPendingPtsUs = remixTrimPtsUs
            innerPendingFrameCount = 0
            innerPendingWasDry = (remixSource == RemixSource.DRY_PCM)
            innerPendingIsRemix = true
            innerPendingRemixTrimFrames = trimChunk

            val accepted = super.handleBuffer(outBuf, remixTrimPtsUs, 1)
            if (!accepted) {
                recordInnerBufferFull()
                return false
            }
            remixPendingTrimPrefixFrames -= trimChunk
            innerPendingBuffer = null
            innerPendingIsRemix = false
            innerPendingRemixTrimFrames = 0
        }

        while (remixNextFrame < remixTargetEndFrame) {
            val remaining = (remixTargetEndFrame - remixNextFrame)
                .coerceAtMost(MAX_OUT_CHUNK_FRAMES.toLong())
                .toInt()
            val ptsUs = computeOutPtsUs(remixNextFrame, sr)
            val outBuf: ByteBuffer
            val writtenFrames: Int
            val wasDry: Boolean

            if (remixSource == RemixSource.WET_STEMS) {
                val requiredFloats = remaining * ch
                if (wetVocalScratch.size < requiredFloats) {
                    wetVocalScratch = FloatArray(requiredFloats)
                    wetAccompScratch = FloatArray(requiredFloats)
                }
                val copied = wetStemRingBuffer.readStems(
                    generation = activeGeneration,
                    startFrame = remixNextFrame,
                    maxFrames = remaining,
                    outVocal = wetVocalScratch,
                    outAccomp = wetAccompScratch,
                    advanceReadCursor = false,
                )
                if (copied <= 0) {
                    remixActive = false
                    return true
                }
                outBuf = prepareOutputByteBuffer(copied * format.frameSizeBytes)
                gainMixer.mixToPcm(
                    vocalInterleaved = wetVocalScratch,
                    accompInterleaved = wetAccompScratch,
                    frameCount = copied,
                    destPcm = outBuf,
                )
                outBuf.flip()
                writtenFrames = copied
                wasDry = false
            } else {
                outBuf = prepareOutputByteBuffer(remaining * format.frameSizeBytes)
                val ok = dryRing.writeRangeToPcm(remixNextFrame, remaining, outBuf)
                if (!ok) {
                    remixActive = false
                    return true
                }
                outBuf.flip()
                writtenFrames = remaining
                wasDry = true
            }

            innerPendingBuffer = outBuf
            innerPendingPtsUs = ptsUs
            innerPendingFrameCount = writtenFrames
            innerPendingWasDry = wasDry
            innerPendingIsRemix = true
            innerPendingRemixTrimFrames = 0

            val accepted = super.handleBuffer(outBuf, ptsUs, 1)
            if (!accepted) {
                recordInnerBufferFull()
                return false
            }
            onRemixChunkAccepted(writtenFrames, ptsUs, sr, wasDry)
            innerPendingBuffer = null
            innerPendingFrameCount = 0
            innerPendingIsRemix = false
        }

        remixActive = false
        return true
    }

    private fun onRemixChunkAccepted(
        frameCount: Int,
        ptsUs: Long,
        sampleRateHz: Int,
        wasDry: Boolean,
    ) {
        remixNextFrame += frameCount.toLong()
        if (wasDry) {
            hasBufferedDryInInner = true
            lastInnerWrittenWasWet = false
            lastInnerWrittenGains = null
        } else {
            hasBufferedDryInInner = false
            lastInnerWrittenWasWet = true
            lastInnerWrittenGains = gainMixer.targetGains
        }
        lastWrittenEndPtsUs = ptsUs + framesToDurationUs(frameCount.toLong(), sampleRateHz)
    }

    private fun completePausedRefill() {
        pausedRefillActive = false
        gainMixer.snapToGains(userTargetGains)
        transitionState(SinkState.RUN_WET)
    }

    private fun writeDryChunkToInner(format: SeparationAudioFormat, frameCount: Int): Boolean {
        val w = dryRing.writeCursorFrames
        val ptsUs = computeOutPtsUs(w, format.sampleRateHz)
        val outBuf = prepareOutputByteBuffer(frameCount * format.frameSizeBytes)
        val ok = dryRing.writeRangeToPcm(w, frameCount, outBuf)
        if (!ok) return false
        outBuf.flip()

        innerPendingBuffer = outBuf
        innerPendingPtsUs = ptsUs
        innerPendingFrameCount = frameCount
        innerPendingWasDry = true

        val accepted = super.handleBuffer(outBuf, ptsUs, 1)
        if (!accepted) {
            recordInnerBufferFull()
            return false
        }
        onInnerChunkAccepted(frameCount, ptsUs, format.sampleRateHz, wasDry = true)
        innerPendingBuffer = null
        innerPendingFrameCount = 0
        return true
    }

    private fun writeWetChunkToInner(format: SeparationAudioFormat, frameCount: Int): Boolean {
        val w = dryRing.writeCursorFrames
        val ch = format.channelCount
        val requiredFloats = frameCount * ch
        if (wetVocalScratch.size < requiredFloats) {
            wetVocalScratch = FloatArray(requiredFloats)
            wetAccompScratch = FloatArray(requiredFloats)
        }

        val copied = wetStemRingBuffer.readStems(
            generation = activeGeneration,
            startFrame = w,
            maxFrames = frameCount,
            outVocal = wetVocalScratch,
            outAccomp = wetAccompScratch,
            advanceReadCursor = true,
        )
        if (copied <= 0) return false

        val ptsUs = computeOutPtsUs(w, format.sampleRateHz)
        val outBuf = prepareOutputByteBuffer(copied * format.frameSizeBytes)
        gainMixer.mixToPcm(
            vocalInterleaved = wetVocalScratch,
            accompInterleaved = wetAccompScratch,
            frameCount = copied,
            destPcm = outBuf,
        )
        outBuf.flip()

        innerPendingBuffer = outBuf
        innerPendingPtsUs = ptsUs
        innerPendingFrameCount = copied
        innerPendingWasDry = false

        val accepted = super.handleBuffer(outBuf, ptsUs, 1)
        if (!accepted) {
            recordInnerBufferFull()
            return false
        }
        onInnerChunkAccepted(copied, ptsUs, format.sampleRateHz, wasDry = false)
        innerPendingBuffer = null
        innerPendingFrameCount = 0
        return true
    }

    private fun onInnerChunkAccepted(
        frameCount: Int,
        ptsUs: Long,
        sampleRateHz: Int,
        wasDry: Boolean,
    ) {
        if (SeparationDiagnostics.enabled) {
            diagOutputChunksLogged++
            if (diagOutputChunksLogged <= 4) {
                SeparationDiagnostics.event(
                    "INNER_OUTPUT",
                    "source=${if (wasDry) "DRY" else "WET"} #$diagOutputChunksLogged state=$currentState " +
                        "frames=$frameCount ptsUs=$ptsUs totalWrittenBefore=$writtenFramesSinceReset " +
                        "gen=$activeGeneration",
                )
            }
            if (wasDry) {
                diagDryFramesSinceReset += frameCount
            } else if (!diagWetCaughtUpLogged && diagDryFramesSinceReset > 0L) {
                diagWetCaughtUpLogged = true
                SeparationDiagnostics.event(
                    "WET_AFTER_DRY",
                    "dryFrames=$diagDryFramesSinceReset " +
                        "dryMs=${framesToDurationUs(diagDryFramesSinceReset, sampleRateHz) / 1000.0} " +
                        "state=$currentState gen=$activeGeneration",
                )
            }
        }
        dryRing.advanceWriteCursorBy(frameCount)
        if (wasDry) {
            hasBufferedDryInInner = true
            lastInnerWrittenWasWet = false
            lastInnerWrittenGains = null
            // Release any wet frames behind W so producer ring stays clear during PRIME_DRY.
            wetStemRingBuffer.advanceReadCursorTo(activeGeneration, dryRing.writeCursorFrames)
        } else {
            hasBufferedDryInInner = false
            lastInnerWrittenWasWet = true
            lastInnerWrittenGains = gainMixer.targetGains
            lastWetUnderrunMarkedMs = clockMs()
            overlapWetStarvationStartMs = TIME_UNSET_MS
            overloadTracker.recordHealthyOutput()
            if (pausedRefillActive) {
                pausedRefillWrittenFrames += frameCount.toLong()
            }
        }
        workerExecutor.notifyOutputConsumed()
        if (firstWrittenPtsUs == DownstreamLatencyCalibrator.TIME_UNSET) {
            firstWrittenPtsUs = ptsUs
        }
        lastWrittenEndPtsUs = ptsUs + framesToDurationUs(frameCount.toLong(), sampleRateHz)
        writtenFramesSinceReset += frameCount.toLong()
        if (isPlaying) {
            playedSinceInnerReset = true
        }
    }

    private fun dispatchDueBoundaries() {
        val w = dryRing.writeCursorFrames
        while (boundaryQueue.isNotEmpty() && boundaryQueue.first().boundaryFrame <= w) {
            val event = boundaryQueue.removeFirst()
            lastDispatchedBoundaryFrame = maxOf(lastDispatchedBoundaryFrame, event.boundaryFrame)
            when (event) {
                is BoundaryEvent.OutputStreamOffset -> {
                    super.setOutputStreamOffsetUs(event.offsetUs)
                }

                is BoundaryEvent.Discontinuity -> {
                    super.handleDiscontinuity()
                    if (event.newAnchorPtsUs != DownstreamLatencyCalibrator.TIME_UNSET) {
                        outputAnchorFrame = w
                        outputAnchorPtsUs = event.newAnchorPtsUs
                    } else {
                        // Fallback continuity anchor if no subsequent buffer provided a new PTS yet.
                        outputAnchorFrame = w
                        outputAnchorPtsUs = lastWrittenEndPtsUs.takeIf {
                            it != DownstreamLatencyCalibrator.TIME_UNSET
                        } ?: DownstreamLatencyCalibrator.TIME_UNSET
                    }
                }

                is BoundaryEvent.SameFormatConfig -> {
                    super.configure(event.config)
                }
            }
        }
    }

    private fun clampFramesToNextBoundary(requestedFrames: Int): Int {
        if (boundaryQueue.isEmpty()) return requestedFrames
        val nextBoundary = boundaryQueue.first().boundaryFrame
        val remainingToBoundary = (nextBoundary - dryRing.writeCursorFrames)
            .coerceAtLeast(0L)
            .coerceAtMost(Int.MAX_VALUE.toLong())
            .toInt()
        return minOf(requestedFrames, remainingToBoundary)
    }

    private fun clearPostResumeAdvanceLatch() {
        awaitingPostResumeAdvance = false
        resumeAnchorInnerPosUs = DownstreamLatencyCalibrator.TIME_UNSET
        clearThrottleStallAnchor()
    }

    private fun clearThrottleStallAnchor() {
        throttleStallAnchorInnerPosUs = DownstreamLatencyCalibrator.TIME_UNSET
        throttleStallStartMs = TIME_UNSET_MS
    }

    /**
     * Drives pending control commands, worker outputs, and tail draining when upstream
     * [handleBuffer] goes silent while [isPlaying] is true.
     *
     * Why this is required for Media3 playlist transitions: when the active track finishes
     * decoding but the next MediaPeriod is not yet prepared (for example an unsupported/corrupt
     * file or slow network track), `ExoPlayerImplInternal.maybeUpdateReadingPeriod()` neither
     * marks the stream final (so `playToEndOfStream()` is never called) nor feeds new buffers,
     * waiting instead for `getCurrentPositionUs()` to reach the track's end. Pumping from the
     * playback thread's periodic `getCurrentPositionUs()` poll prevents ~600 ms of buffered
     * `dryRing` audio from staying trapped and triggering Media3's 10 s `StuckPlayerException`.
     */
    private fun pumpOnInputQuiescenceIfNeeded() {
        val lastInputMs = lastHandleBufferWallMs
        if (lastInputMs == TIME_UNSET_MS) return
        val nowMs = clockMs()
        val quiescentMs = (nowMs - lastInputMs).coerceAtLeast(0L)
        if (quiescentMs < INPUT_QUIESCENCE_PUMP_DELAY_MS) return

        val hasBufferedWork =
            remixActive ||
                innerPendingBuffer != null ||
                dryRing.bufferedLeadFrames > 0 ||
                pendingControlCommand.get() != null
        if (!hasBufferedWork) return

        inQuiescencePump = true
        try {
            applyPendingControlCommands(inHandleBuffer = false)

            val crossTransition = pendingCrossFormatTransition
            if (crossTransition != null) {
                driveCrossFormatDrain(crossTransition)
                return
            }

            if (currentState == SinkState.BYPASS || currentState == SinkState.BYPASS_UNSUPPORTED) {
                return
            }

            val format = activeEval?.separationFormat ?: return
            ensureEnginePreparedAndFeed(format)
            advanceStateTransitions(format)
            pumpDownstream(format)

            // Skip quiescent dry tail flushing once real EOS has been requested: playToEndOfStream()
            // already submitted worker drainEos() for full wet WOLA tail output and guards hangs
            // with eosHardTimeoutMs, so AudioTrack backpressure > 120 ms must not leak dry audio.
            if (!eosRequested &&
                quiescentMs >= INPUT_QUIESCENCE_TAIL_FLUSH_DELAY_MS &&
                currentState != SinkState.BYPASS &&
                currentState != SinkState.BYPASS_UNSUPPORTED &&
                currentState != SinkState.HIDDEN_PREROLL &&
                !remixActive &&
                innerPendingBuffer == null &&
                dryRing.bufferedLeadFrames > 0 &&
                !shouldThrottleSteadyWrite()
            ) {
                // Only wait for the worker if submitted full blocks can still yield additional wet
                // frames past the causal WOLA + L=4 lookahead delay. Remaining sub-block / delay
                // tail frames cannot be separated without either a subsequent block or drainEos().
                val totalDelayFrames = totalDelayFramesForRate(format.sampleRateHz).toLong()
                val expectedWetCeiling = (engineSubmittedCursor - totalDelayFrames).coerceAtLeast(0L)
                val hasInFlightWorkerBlocks =
                    enginePreparedForGeneration &&
                        workerExecutor.isSessionReady &&
                        dryRing.writeCursorFrames < expectedWetCeiling
                val workerDrainTimedOut = quiescentMs >= eosHardTimeoutMs
                if (!hasInFlightWorkerBlocks || workerDrainTimedOut) {
                    flushQuiescentTailAsDry(format)
                }
            }
        } finally {
            inQuiescencePump = false
        }
    }

    private fun flushQuiescentTailAsDry(format: SeparationAudioFormat) {
        val wasWetPipeline = currentState == SinkState.RUN_WET ||
            currentState == SinkState.GRACE_UNITY ||
            currentState == SinkState.PREFILL_WET ||
            currentState == SinkState.ABSORB_LEAD
        var flushedAnyDry = false
        while (dryRing.bufferedLeadFrames > 0 && innerPendingBuffer == null) {
            dispatchDueBoundaries()
            val toWrite = clampFramesToNextBoundary(
                minOf(dryRing.bufferedLeadFrames, MAX_OUT_CHUNK_FRAMES),
            )
            if (toWrite <= 0) break
            if (!writeDryChunkToInner(format, toWrite)) break
            flushedAnyDry = true
            if (dryRing.writeCursorFrames > engineSubmittedCursor) {
                // If upstream handleBuffer() later resumes after a transient network stall rather
                // than an unprepared next track, force ensureEnginePreparedAndFeed() to re-anchor
                // the causal engine at the advanced writeCursor using dryRing's history tail.
                enginePreparedForGeneration = false
            }
        }
        if (flushedAnyDry && currentState == SinkState.RUN_WET) {
            // Drop into PRIME_DRY with ramp-back even on an exact block boundary: wetReadyCursor is
            // now behind writeCursorFrames by the causal WOLA delay, so resuming upstream audio
            // must wait for wet catch-up without false wet-underrun strikes or a gain step.
            transitionState(SinkState.PRIME_DRY)
            if (wasWetPipeline && desiredEnabled) {
                resumeWetWithRampAfterDryFallback = true
            }
        } else if (currentState == SinkState.DRAIN_TO_BYPASS &&
            dryRing.bufferedLeadFrames == 0 &&
            innerPendingBuffer == null
        ) {
            completeDrainToBypass()
        }
    }

    private fun isAwaitingPostResumeAdvance(innerPosUs: Long): Boolean {
        if (!awaitingPostResumeAdvance) return false
        if (innerPosUs == DownstreamLatencyCalibrator.TIME_UNSET) return true
        val anchor = resumeAnchorInnerPosUs
        if (anchor == DownstreamLatencyCalibrator.TIME_UNSET || innerPosUs < anchor) {
            // Re-anchor if the first post-play position was unavailable or crossed a backward PTS
            // discontinuity so the latch cannot stay stuck open indefinitely.
            resumeAnchorInnerPosUs = innerPosUs
            return true
        }
        val requiredAdvanceUs = (RESUME_ADVANCE_CONFIRM_MARGIN_WALL_US * playbackSpeed.toDouble())
            .toLong()
            .coerceIn(MIN_RESUME_ADVANCE_CONFIRM_US, MAX_RESUME_ADVANCE_CONFIRM_US)
        if (innerPosUs - anchor >= requiredAdvanceUs) {
            clearPostResumeAdvanceLatch()
            return false
        }
        return true
    }

    private fun shouldThrottleSteadyWrite(): Boolean {
        if (currentState != SinkState.RUN_WET && currentState != SinkState.GRACE_UNITY) {
            clearThrottleStallAnchor()
            return false
        }
        if (lastWrittenEndPtsUs == DownstreamLatencyCalibrator.TIME_UNSET) {
            clearThrottleStallAnchor()
            return false
        }
        val innerPosUs = normalizedInnerPositionUs()
        if (isAwaitingPostResumeAdvance(innerPosUs)) {
            clearThrottleStallAnchor()
            return false
        }
        val nowMs = clockMs()
        val throttled = calibrator.shouldThrottle(
            lastWrittenEndPtsUs = lastWrittenEndPtsUs,
            firstWrittenPtsUs = firstWrittenPtsUs,
            innerPosUs = innerPosUs,
            playbackSpeed = playbackSpeed,
            isPlaying = isPlaying,
            nowWallUs = nowMs * 1_000L,
        )
        if (!throttled) {
            clearThrottleStallAnchor()
            return false
        }
        if (innerPosUs == DownstreamLatencyCalibrator.TIME_UNSET) {
            clearThrottleStallAnchor()
            return true
        }
        // Mid-playback stall watchdog: if AudioTrack stops advancing (e.g. CBLK_DISABLED after a
        // Bluetooth/HAL jitter or AudioFlinger buffer timeout) while diffWallUs still exceeds the
        // throttle threshold, keeping writes throttled would prevent AudioTrack::restartIfDisabled()
        // and maybeReportUnderrun() from ever running, ending in Media3's 10 s StuckPlayerException.
        if (throttleStallAnchorInnerPosUs != innerPosUs || throttleStallStartMs == TIME_UNSET_MS) {
            throttleStallAnchorInnerPosUs = innerPosUs
            throttleStallStartMs = nowMs
            return true
        }
        if ((nowMs - throttleStallStartMs) >= THROTTLE_INNER_STALL_RECOVERY_MS) {
            awaitingPostResumeAdvance = true
            resumeAnchorInnerPosUs = innerPosUs
            clearThrottleStallAnchor()
            // Keep lastThrottledWallMs fresh so a synchronous onUnderrun() on the immediate write
            // is attributed to throttling and bumps the calibrator floor.
            lastThrottledWallMs = nowMs
            return false
        }
        return true
    }

    private fun recordInnerBufferFull() {
        if (lastWrittenEndPtsUs == DownstreamLatencyCalibrator.TIME_UNSET) return
        val innerPosUs = normalizedInnerPositionUs()
        if (isAwaitingPostResumeAdvance(innerPosUs)) {
            // Avoid inflating calibratedDownstreamWallUs with a frozen pre-advance position while
            // topping up a RESUMING AudioTrack to its startThresholdInFrames.
            return
        }
        val innerBufUs = super.getAudioTrackBufferSizeUs()
        val nowWallUs = clockMs() * 1_000L
        calibrator.onInnerBufferFull(
            lastWrittenEndPtsUs = lastWrittenEndPtsUs,
            firstWrittenPtsUs = firstWrittenPtsUs,
            innerPosUs = innerPosUs,
            innerBufferSizeUs = innerBufUs,
            playbackSpeed = playbackSpeed,
            isPlaying = isPlaying,
            nowWallUs = nowWallUs,
        )
    }

    private fun normalizedInnerPositionUs(): Long {
        val raw = super.getCurrentPositionUs(/* sourceEnded = */ false)
        return if (raw == AudioSink.CURRENT_POSITION_NOT_SET || raw == C.TIME_UNSET) {
            DownstreamLatencyCalibrator.TIME_UNSET
        } else {
            raw
        }
    }

    private fun computeOutPtsUs(frameIndex: Long, sampleRateHz: Int): Long {
        val anchorPts = if (outputAnchorPtsUs == DownstreamLatencyCalibrator.TIME_UNSET) 0L else outputAnchorPtsUs
        val deltaFrames = (frameIndex - outputAnchorFrame).coerceAtLeast(0L)
        return anchorPts + framesToDurationUs(deltaFrames, sampleRateHz)
    }

    private fun prepareOutputByteBuffer(requiredBytes: Int): ByteBuffer {
        if (outputByteBuffer.capacity() < requiredBytes) {
            outputByteBuffer = ByteBuffer.allocateDirect(requiredBytes).order(ByteOrder.nativeOrder())
        }
        outputByteBuffer.clear()
        outputByteBuffer.limit(requiredBytes)
        return outputByteBuffer
    }

    /**
     * Consumes the armed manual-seek token on the first post-flush PCM buffer and returns the PTS
     * that should be used for downstream forwarding, or `null` when the entire buffer was hidden
     * pre-roll and must not reach the inner sink.
     */
    private fun observeOutputStreamOffsetForPcm(presentationTimeUs: Long) {
        val latest = latestOutputStreamOffsetUs ?: return
        val verified = verifiedOutputStreamOffsetUs
        if (verified == null) {
            if (presentationTimeUs >= latest - OUTPUT_STREAM_OFFSET_EARLY_TOLERANCE_US) {
                verifiedOutputStreamOffsetUs = latest
                offsetCandidateAwaitingPcm = false
            }
            return
        }
        if (latest == verified) {
            if (presentationTimeUs < latest - OUTPUT_STREAM_OFFSET_EARLY_TOLERANCE_US) {
                // Decoder timestamps are behind the advertised stream origin, so neither value can
                // safely anchor hidden seek; clear it and let raw-seek fallback re-anchor.
                verifiedOutputStreamOffsetUs = null
            }
            return
        }
        if (!offsetCandidateAwaitingPcm) return
        offsetCandidateAwaitingPcm = false
        // Tolerate small negative encoder-delay timestamps, but reject offsets that run ahead of
        // the decoder clock (e.g. gapless playlist offsets when the decoder base did not advance).
        if (presentationTimeUs >= latest - OUTPUT_STREAM_OFFSET_EARLY_TOLERANCE_US) {
            verifiedOutputStreamOffsetUs = latest
        }
    }

    private fun consumeHiddenPrerollForIncomingBuffer(
        buffer: ByteBuffer,
        presentationTimeUs: Long,
    ): Long? {
        var effectivePtsUs = presentationTimeUs
        // The host may cancel an armed request after flush() copied it onto the audio thread; only
        // consume tokens still pending in the controller so stale cancelation cannot drop PCM.
        val request = pendingHiddenPreroll?.takeIf { hiddenSeekPrerollController.isPending(it.token) }
        if (request == null && pendingHiddenPreroll != null) {
            pendingHiddenPreroll = null
        }
        if (request != null && buffer.hasRemaining() && presentationTimeUs != C.TIME_UNSET) {
            pendingHiddenPreroll = null
            hiddenSeekPrerollController.finish(request.token)
            val eval = activeEval
            val rawFormat = eval?.audioSinkConfig?.format
            val separationFormat = eval?.separationFormat
            val observedFrameSizeBytes = rawFormat?.let { pcmFrameSizeBytesFor(it) } ?: 0
            val observedSampleRate = rawFormat?.sampleRate ?: 0
            if (observedFrameSizeBytes > 0 && observedSampleRate > 0) {
                val observedFrames = buffer.remaining() / observedFrameSizeBytes
                if (observedFrames > 0) {
                    val frameDurationUs = (observedFrames.toLong() * 1_000_000L + observedSampleRate - 1) /
                        observedSampleRate
                    hiddenSeekPrerollController.noteObservedFrameDuration(request.trackKey, frameDurationUs)
                }
            }
            // Why anchor in the decoder PTS domain: Rhythm's timeline/stream offset can be nonzero
            // (observed ~1e12 us on device); decoder output PTS is streamOffsetUs + mediaPositionUs
            // and DefaultAudioSink subtracts outputStreamOffsetUs when mapping back to timeline time.
            // Validate candidates against the raw seek window: after gapless track changes ExoPlayer
            // may advance outputStreamOffsetUs even though decoder PCM still uses the prior base.
            val rawSeekTargetUs = request.rawSeekTargetMs * 1_000L
            val rawLeadUs = (request.targetPositionUs - rawSeekTargetUs).coerceAtLeast(0L)
            val capacitySampleRate = rawFormat?.sampleRate ?: separationFormat?.sampleRateHz ?: 0
            fun isPlausibleOffset(offset: Long?): Boolean {
                if (offset == null) return false
                val candidateLeadUs = request.targetPositionUs + offset - presentationTimeUs
                if (candidateLeadUs <= 0L) return false
                if (candidateLeadUs > rawLeadUs + HIDDEN_LEAD_PLAUSIBILITY_SLACK_US) return false
                return capacitySampleRate <= 0 ||
                    durationUsToFrames(candidateLeadUs, capacitySampleRate) <= dryRing.leadCapacityFrames
            }
            val latestOffset = latestOutputStreamOffsetUs
            val verifiedOffset = verifiedOutputStreamOffsetUs
            val streamOffsetUs = when {
                isPlausibleOffset(verifiedOffset) -> verifiedOffset!!
                isPlausibleOffset(latestOffset) -> {
                    verifiedOutputStreamOffsetUs = latestOffset
                    latestOffset!!
                }
                else -> {
                    // Emergency anchor: relate first PCM directly to the raw seek target so hidden
                    // pre-roll can never drop hundreds of seconds of raw PCM due to a stale offset.
                    presentationTimeUs - rawSeekTargetUs
                }
            }
            val targetPtsUs = request.targetPositionUs + streamOffsetUs
            val leadUs = targetPtsUs - presentationTimeUs
            val wetFormat = if (desiredEnabled &&
                eval?.isSupported == true &&
                hiddenPrerollDeferredDrainTarget == null &&
                currentState != SinkState.BYPASS &&
                currentState != SinkState.BYPASS_UNSUPPORTED &&
                currentState != SinkState.DRAIN_TO_BYPASS
            ) {
                separationFormat
            } else {
                null
            }
            var hiddenStarted = false
            var wetAbortReason = ""
            var wetLeadFrames = 0L
            if (wetFormat != null) {
                val leadFrames = if (leadUs > 0L) {
                    durationUsToFrames(leadUs, wetFormat.sampleRateHz)
                } else {
                    0L
                }
                wetLeadFrames = leadFrames
                if (leadFrames > 0L && leadFrames <= dryRing.leadCapacityFrames.toLong()) {
                    startHiddenPreroll(
                        request = request,
                        firstPtsUs = presentationTimeUs,
                        targetPtsUs = targetPtsUs,
                        streamOffsetUs = streamOffsetUs,
                        format = wetFormat,
                        leadUs = leadUs,
                        leadFrames = leadFrames,
                    )
                    hiddenStarted = true
                } else {
                    wetAbortReason = "wet_lead_out_of_range"
                }
            }
            if (!hiddenStarted) {
                // Why always raw-drop on fallback: the host still physically sought early,
                // so even when separation is disabled/unsupported by the time PCM arrives (or the
                // wet lead is degenerate), the sink must discard exactly the frames before target;
                // otherwise playback clock and audio stay permanently ahead/behind the logical seek.
                val sampleRate = rawFormat?.sampleRate ?: separationFormat?.sampleRateHz ?: 0
                val frameSizeBytes = rawFormat?.let { pcmFrameSizeBytesFor(it) } ?: 0
                val leadFrames = if (leadUs > 0L && sampleRate > 0 && frameSizeBytes > 0) {
                    durationUsToFrames(leadUs, sampleRate)
                } else {
                    0L
                }
                if (leadFrames > 0L) {
                    if (currentState == SinkState.DRAIN_TO_BYPASS) {
                        completeDrainToBypass()
                    }
                    hiddenRawDropToken = request.token
                    hiddenRawDropFramesRemaining = leadFrames
                    hiddenRawDropTotalFrames = leadFrames
                    hiddenRawDropFrameSizeBytes = frameSizeBytes
                    hiddenRawDropTargetPtsUs = targetPtsUs
                    if (SeparationDiagnostics.enabled) {
                        SeparationDiagnostics.event(
                            "HIDDEN_RAW_START",
                            "token=${request.token} state=$currentState " +
                                "reason=${wetAbortReason.ifEmpty { "separation_unavailable" }} " +
                                "targetUs=${request.targetPositionUs} targetPtsUs=$targetPtsUs " +
                                "streamOffsetUs=$streamOffsetUs firstPtsUs=$presentationTimeUs " +
                                "leadUs=$leadUs leadFrames=$leadFrames wetLeadFrames=$wetLeadFrames " +
                                "frameSize=$frameSizeBytes sr=$sampleRate",
                        )
                    }
                } else {
                    hiddenSeekPrerollController.markDisplayCompleted(request.token)
                    if (SeparationDiagnostics.enabled) {
                        val reason = when {
                            leadUs <= 0L -> "non_positive_lead"
                            wetAbortReason.isNotEmpty() -> wetAbortReason
                            sampleRate <= 0 || frameSizeBytes <= 0 -> "no_active_format"
                            else -> "invalid_raw_lead"
                        }
                        SeparationDiagnostics.event(
                            "HIDDEN_ABORT",
                            "token=${request.token} reason=$reason state=$currentState " +
                                "targetUs=${request.targetPositionUs} targetPtsUs=$targetPtsUs " +
                                "streamOffsetUs=$streamOffsetUs firstPtsUs=$presentationTimeUs " +
                                "leadUs=$leadUs leadFrames=$leadFrames wetLeadFrames=$wetLeadFrames " +
                                "leadCapacity=${dryRing.leadCapacityFrames} frameSize=$frameSizeBytes " +
                                "sr=$sampleRate",
                        )
                    }
                }
            }
        }

        if (hiddenRawDropFramesRemaining > 0L) {
            val frameSize = hiddenRawDropFrameSizeBytes
            if (frameSize <= 0) {
                hiddenRawDropFramesRemaining = 0L
                return effectivePtsUs
            }
            val framesInBuffer = buffer.remaining() / frameSize
            val dropFrames = minOf(framesInBuffer.toLong(), hiddenRawDropFramesRemaining).toInt()
            if (dropFrames > 0) {
                buffer.position(buffer.position() + dropFrames * frameSize)
                hiddenRawDropFramesRemaining -= dropFrames.toLong()
            }
            if (hiddenRawDropFramesRemaining == 0L) {
                effectivePtsUs = hiddenRawDropTargetPtsUs
                hiddenSeekPrerollController.markDisplayCompleted(hiddenRawDropToken)
                if (SeparationDiagnostics.enabled) {
                    SeparationDiagnostics.event(
                        "HIDDEN_RAW_DONE",
                        "droppedFrames=${hiddenRawDropTotalFrames} targetPtsUs=${hiddenRawDropTargetPtsUs} " +
                            "remainingBytes=${buffer.remaining()} state=$currentState",
                    )
                }
            }
            if (!buffer.hasRemaining()) {
                return null
            }
        }
        return effectivePtsUs
    }

    private fun startHiddenPreroll(
        request: HiddenSeekPrerollController.Request,
        firstPtsUs: Long,
        targetPtsUs: Long,
        streamOffsetUs: Long,
        format: SeparationAudioFormat,
        leadUs: Long,
        leadFrames: Long,
    ) {
        hiddenPrerollToken = request.token
        hiddenPrerollLeadFrames = leadFrames
        hiddenPrerollTargetPtsUs = targetPtsUs
        hiddenPrerollStartMs = clockMs()
        hiddenPrerollTargetInputMs = TIME_UNSET_MS
        hiddenPrerollDeferredDrainTarget = null
        // Why anchor at leadFrames rather than 0: dryRing/wetRing coordinates start at the raw
        // decoder seek point (target minus the raw seek offset). Pre-roll frames below leadFrames
        // are discarded; the first forwarded target frame is anchored to the logical seek target
        // translated into the decoder PTS domain.
        outputAnchorFrame = leadFrames
        outputAnchorPtsUs = targetPtsUs
        prefillFirstFrameMs = TIME_UNSET_MS
        gainMixer.snapToGains(userTargetGains)
        if (SeparationDiagnostics.enabled) {
            val requiredFrames = requiredHiddenPrerollFramesForRate(format.sampleRateHz)
            SeparationDiagnostics.event(
                "HIDDEN_START",
                "token=${request.token} targetUs=${request.targetPositionUs} targetPtsUs=$targetPtsUs " +
                    "streamOffsetUs=$streamOffsetUs firstPtsUs=$firstPtsUs leadUs=$leadUs " +
                    "leadFrames=$leadFrames requiredFrames=$requiredFrames " +
                    "sr=${format.sampleRateHz} state=$currentState " +
                    "sessionReady=${workerExecutor.isSessionReady} enginePrepared=$enginePreparedForGeneration " +
                    "gen=$activeGeneration",
            )
        }
        transitionState(SinkState.HIDDEN_PREROLL)
        startHiddenPrerollPumpPolling(request.token)
    }

    private fun startHiddenPrerollPumpPolling(token: Long) {
        stopHiddenPrerollPumpPolling()
        val looper = Looper.myLooper() ?: return
        val handler = Handler(looper)
        hiddenPumpHandler = handler
        hiddenPumpToken = token
        var attempts = 0
        lateinit var runnable: Runnable
        runnable = Runnable {
            if (hiddenPumpToken != token) return@Runnable
            attempts++
            val format = activeEval?.separationFormat
            if (format == null) {
                stopHiddenPrerollPumpPolling()
                return@Runnable
            }
            if (hiddenPrerollToken == token) {
                advanceStateTransitions(format)
            }
            pumpDownstream(format)
            // Keep ticking while hidden pre-roll is unresolved or while the first target chunk is
            // still waiting on inner backpressure; otherwise stop immediately.
            val stillNeedsTicks = hiddenPrerollToken == token || innerPendingBuffer != null
            if (stillNeedsTicks && attempts < MAX_HIDDEN_PUMP_POLL_TICKS) {
                handler.postDelayed(runnable, HIDDEN_PUMP_POLL_INTERVAL_MS)
            } else if (hiddenPumpToken == token) {
                stopHiddenPrerollPumpPolling()
            }
        }
        hiddenPumpRunnable = runnable
        handler.postDelayed(runnable, HIDDEN_PUMP_POLL_INTERVAL_MS)
    }

    private fun stopHiddenPrerollPumpPolling() {
        hiddenPumpHandler?.let { handler ->
            hiddenPumpRunnable?.let { handler.removeCallbacks(it) }
        }
        hiddenPumpHandler = null
        hiddenPumpRunnable = null
        hiddenPumpToken = 0L
    }

    private fun finishHiddenPrerollToTarget(
        format: SeparationAudioFormat,
        nextState: SinkState?,
        reason: String,
    ) {
        val requestedTarget = hiddenPrerollLeadFrames
        // EOS-short finish may reach here with fewer decoded frames than the logical target; anchor
        // at the frames that actually exist so cursors never point past totalWrittenFrames.
        val target = minOf(requestedTarget, dryRing.totalWrittenFrames)
        val targetInputReady = dryRing.totalWrittenFrames >= requestedTarget
        val wetAtTarget = if (enginePreparedForGeneration) {
            wetStemRingBuffer.availableFramesFrom(activeGeneration, requestedTarget)
        } else {
            0
        }
        if (dryRing.writeCursorFrames < target) {
            dryRing.advanceWriteCursorTo(target)
        }
        wetStemRingBuffer.advanceReadCursorTo(activeGeneration, target)
        val targetPtsUs = hiddenPrerollTargetPtsUs
        outputAnchorFrame = target
        if (targetPtsUs != DownstreamLatencyCalibrator.TIME_UNSET) {
            outputAnchorPtsUs = targetPtsUs
        }
        if (SeparationDiagnostics.enabled) {
            val waitedAfterTargetMs = if (hiddenPrerollTargetInputMs != TIME_UNSET_MS) {
                clockMs() - hiddenPrerollTargetInputMs
            } else {
                -1L
            }
            val totalHiddenMs = if (hiddenPrerollStartMs != TIME_UNSET_MS) {
                clockMs() - hiddenPrerollStartMs
            } else {
                -1L
            }
            SeparationDiagnostics.event(
                "HIDDEN_DONE",
                "reason=$reason gen=$activeGeneration leadFrames=$requestedTarget targetUs=$targetPtsUs " +
                    "wetAtTarget=$wetAtTarget targetInputReady=$targetInputReady " +
                    "waitedAfterTargetMs=$waitedAfterTargetMs totalHiddenMs=$totalHiddenMs " +
                    "next=${nextState ?: "DRAIN"} buffered=${dryRing.bufferedLeadFrames} " +
                    "cursor=${dryRing.writeCursorFrames} sr=${format.sampleRateHz} " +
                    "sessionReady=${workerExecutor.isSessionReady} enginePrepared=$enginePreparedForGeneration",
            )
        }
        hiddenSeekPrerollController.markDisplayCompleted(hiddenPrerollToken)
        hiddenPrerollToken = 0L
        hiddenPrerollLeadFrames = 0L
        hiddenPrerollTargetPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        hiddenPrerollStartMs = TIME_UNSET_MS
        hiddenPrerollTargetInputMs = TIME_UNSET_MS
        hiddenPrerollDeferredDrainTarget = null
        if (nextState != null) {
            when (nextState) {
                SinkState.RUN_WET -> gainMixer.snapToGains(userTargetGains)
                SinkState.GRACE_UNITY -> gainMixer.snapToGains(SourceSeparationMixCurve.UNITY_GAINS)
                else -> Unit
            }
            transitionState(nextState)
        }
    }

    private fun cancelPendingHiddenPreroll() {
        pendingHiddenPreroll?.let { hiddenSeekPrerollController.finish(it.token) }
        pendingHiddenPreroll = null
        stopHiddenPrerollPumpPolling()
        hiddenSeekPrerollController.cancel()
    }

    private fun requiredHiddenPrerollFramesForRate(sampleRateHz: Int): Long {
        if (sampleRateHz <= 0) return HiddenSeekPrerollController.MODEL_PREROLL_FRAMES_44K.toLong()
        return ceil(
            HiddenSeekPrerollController.MODEL_PREROLL_FRAMES_44K.toDouble() * sampleRateHz / 44_100.0,
        ).toLong()
    }

    private fun pcmFrameSizeBytesFor(format: Format): Int {
        val encoding = mapMedia3PcmEncoding(format.pcmEncoding) ?: return 0
        if (format.channelCount <= 0) return 0
        return format.channelCount * encoding.bytesPerSample
    }

    private fun clearStreamPipelineState(preservePausedRefill: Boolean) {
        stopHiddenPrerollPumpPolling()
        bypassInnerPendingBuffer = null
        bypassInnerPendingPtsUs = 0L
        innerPendingBuffer = null
        innerPendingFrameCount = 0
        innerPendingPtsUs = 0L
        innerPendingWasDry = false
        innerPendingIsRemix = false
        innerPendingRemixTrimFrames = 0
        remixActive = false
        remixNextFrame = 0L
        remixTargetEndFrame = 0L
        remixPendingTrimPrefixFrames = 0
        pendingPausedInnerRemix.set(false)
        playedSinceInnerReset = false
        lastDispatchedBoundaryFrame = 0L
        lastInnerWrittenWasWet = false
        lastInnerWrittenGains = null
        boundaryQueue.clear()
        pendingDiscontinuityForNextInput = null
        dryRing.reset()
        outputAnchorFrame = 0L
        outputAnchorPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        firstWrittenPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        lastWrittenEndPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        writtenFramesSinceReset = 0L
        hasBufferedDryInInner = false
        eosRequested = false
        eosForwardedToInner = false
        eosStartMs = TIME_UNSET_MS
        lastThrottledWallMs = TIME_UNSET_MS
        lastHandleBufferWallMs = TIME_UNSET_MS
        lastWetUnderrunMarkedMs = TIME_UNSET_MS
        overlapWetStarvationStartMs = TIME_UNSET_MS
        resumeWetWithRampAfterDryFallback = false
        clearPostResumeAdvanceLatch()
        prefillFirstFrameMs = TIME_UNSET_MS
        absorbLeadStartMs = TIME_UNSET_MS
        hiddenPrerollToken = 0L
        hiddenRawDropToken = 0L
        hiddenPrerollLeadFrames = 0L
        hiddenPrerollTargetPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        hiddenPrerollStartMs = TIME_UNSET_MS
        hiddenPrerollTargetInputMs = TIME_UNSET_MS
        hiddenPrerollDeferredDrainTarget = null
        hiddenRawDropFramesRemaining = 0L
        hiddenRawDropTotalFrames = 0L
        hiddenRawDropFrameSizeBytes = 0
        hiddenRawDropTargetPtsUs = DownstreamLatencyCalibrator.TIME_UNSET
        pausedRefillWrittenFrames = 0L
        if (!preservePausedRefill) {
            pausedRefillActive = false
        }
        val nextGen = workerExecutor.invalidateGeneration()
        activeGeneration = nextGen
        wetStemRingBuffer.resetForGeneration(nextGen, startFrame = 0L)
        enginePreparedForGeneration = false
        engineSubmittedCursor = 0L
        engineEosSubmitted = false
        workerEosCompletedGeneration = -1L
    }

    private fun shouldTriggerPausedZeroOffsetRefillNow(): Boolean {
        val eval = activeEval ?: return false
        if (!eval.isSupported) return false
        if (!isPausedRefillEligible()) return false
        // Require previously written audio in inner (non-IDLE / non-reset) so we only flush stale dry buffer.
        if (writtenFramesSinceReset <= 0L) return false
        if (hasBufferedDryInInner) return true
        // In GRACE_UNITY with an unprepared engine (e.g., post-seek PRIME_DRY), fall back to TrackSelector refill.
        return currentState == SinkState.GRACE_UNITY && (!enginePreparedForGeneration || !workerExecutor.isSessionReady)
    }

    private fun armPausedZeroOffsetRefillAndTrigger() {
        val listener = downstreamListener ?: return
        pausedRefillActive = true
        pausedRefillWrittenFrames = 0L
        trackBridge.triggerPausedZeroOffsetRefill(listener)
    }

    private fun evaluateConfig(config: AudioSink.AudioSinkConfig): FormatEvaluation {
        val format = config.format
        val periodUid = config.mediaPeriodId?.periodUid

        if (!MimeTypes.AUDIO_RAW.equals(format.sampleMimeType, ignoreCase = true)) {
            return FormatEvaluation(
                audioSinkConfig = config,
                periodUid = periodUid,
                separationFormat = null,
                unsupportedReason = SeparationUnsupportedReason.PASSTHROUGH_NO_PCM_FALLBACK,
            )
        }

        val snooped = trackBridge.findSnoopedAudioFormat(periodUid)
        if (snooped?.isOpusAmbisonics == true) {
            return FormatEvaluation(
                audioSinkConfig = config,
                periodUid = periodUid,
                separationFormat = null,
                unsupportedReason = SeparationUnsupportedReason.OPUS_AMBISONICS,
            )
        }

        val pcmEncoding = mapMedia3PcmEncoding(format.pcmEncoding)
        if (pcmEncoding == null) {
            return FormatEvaluation(
                audioSinkConfig = config,
                periodUid = periodUid,
                separationFormat = null,
                unsupportedReason = SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED,
            )
        }

        val channelMask = if (format.channelMask == Format.NO_VALUE) {
            SeparationAudioFormat.NO_CHANNEL_MASK
        } else {
            format.channelMask
        }
        val outputMapping = config.outputChannelMapping?.toArray()
        val sepFormat = SeparationAudioFormat(
            sampleRateHz = format.sampleRate,
            channelCount = format.channelCount,
            encoding = pcmEncoding,
            channelMask = channelMask,
            outputChannelMapping = outputMapping,
        )

        return when (AudioFormatGate.validate(sepFormat)) {
            is AudioFormatValidationResult.Supported -> FormatEvaluation(
                audioSinkConfig = config,
                periodUid = periodUid,
                separationFormat = sepFormat,
                unsupportedReason = null,
            )

            is AudioFormatValidationResult.Unsupported -> FormatEvaluation(
                audioSinkConfig = config,
                periodUid = periodUid,
                separationFormat = null,
                unsupportedReason = SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED,
            )
        }
    }

    private fun isSeparationEffectivelyActive(): Boolean {
        return desiredEnabled ||
            graceActive.get() ||
            (currentState == SinkState.DRAIN_TO_BYPASS && drainTarget == DrainTarget.BYPASS_UNSUPPORTED)
    }

    private fun shouldFallbackToDryForOverlapStarvation(nowMs: Long): Boolean {
        if (!isPlaying || writtenFramesSinceReset <= 0L) return false
        if (lastWrittenEndPtsUs != DownstreamLatencyCalibrator.TIME_UNSET &&
            calibrator.isCalibrated &&
            !calibrator.isCalibrationArmed &&
            calibrator.hasStartedAdvancing
        ) {
            val innerPosUs = normalizedInnerPositionUs()
            if (innerPosUs != DownstreamLatencyCalibrator.TIME_UNSET) {
                val diffWallUs = DownstreamLatencyCalibrator.computeDiffWallUs(
                    lastWrittenEndPtsUs = lastWrittenEndPtsUs,
                    innerPosUs = innerPosUs,
                    playbackSpeed = playbackSpeed,
                )
                return (diffWallUs - calibrator.calibratedDownstreamWallUs) < OVERLAP_DRY_FALLBACK_HEADROOM_WALL_US
            }
        }
        if (overlapWetStarvationStartMs == TIME_UNSET_MS) {
            overlapWetStarvationStartMs = nowMs
            return false
        }
        return (nowMs - overlapWetStarvationStartMs) >= OVERLAP_DRY_FALLBACK_WAIT_MS
    }

    private fun transitionState(newState: SinkState) {
        if (SeparationDiagnostics.enabled && currentState != newState) {
            val w = dryRing.writeCursorFrames
            val wetAvail = if (enginePreparedForGeneration) {
                wetStemRingBuffer.availableFramesFrom(activeGeneration, w)
            } else {
                0
            }
            val prefillAgeMs = if (prefillFirstFrameMs != TIME_UNSET_MS) {
                clockMs() - prefillFirstFrameMs
            } else {
                -1L
            }
            SeparationDiagnostics.event(
                "STATE",
                "${currentState}->${newState} w=$w buffered=${dryRing.bufferedLeadFrames} " +
                    "wetAvail=$wetAvail prefillAgeMs=$prefillAgeMs " +
                    "sessionReady=${workerExecutor.isSessionReady} gen=$activeGeneration",
            )
        }
        if (currentState != newState) {
            currentState = newState
        }
        if (newState != SinkState.RUN_WET && newState != SinkState.GRACE_UNITY) {
            overlapWetStarvationStartMs = TIME_UNSET_MS
        }
        if (newState != SinkState.PRIME_DRY) {
            resumeWetWithRampAfterDryFallback = false
        }
        publishPhase()
    }

    private fun publishPausedDisablePhase() {
        if (!desiredEnabled &&
            writtenFramesSinceReset > 0L &&
            lastInnerWrittenWasWet &&
            currentState != SinkState.BYPASS
        ) {
            pendingPausedInnerRemix.set(true)
        }
        synchronized(phasePublishLock) {
            if (desiredEnabled) return
            val pending = pendingControlCommand.get()
            val pendingRelease = !graceActive.get() &&
                (pending is ControlCommand.GraceExpired || pending is ControlCommand.ForceDisable)
            val blocked = !pendingRelease && isSeparationEffectivelyActive()
            val phase = if (blocked) SeparationSessionPhase.GRACE_UNITY else SeparationSessionPhase.IDLE
            currentPhase = phase
            callbacks.onSessionPhaseChanged(
                phase = phase,
                isAudioOffloadBlocked = blocked,
            )
        }
    }

    /**
     * Re-publishes any queued disable/grace-expiry command right after the audio loop becomes idle
     * (`pause()` or post-EOS `playToEndOfStream()`). Pairs with the `@Volatile` `isPlaying` /
     * `eosForwardedToInner` checks in `setSeparationEnabled`, `forceDisableImmediately`, and
     * `onGracePeriodExpired` so a concurrent pause cannot strand `isAudioOffloadBlocked = true`.
     */
    private fun publishPendingDisableStateIfIdle() {
        val pending = pendingControlCommand.get() ?: return
        if (!desiredEnabled && (
                pending is ControlCommand.GraceExpired ||
                    pending is ControlCommand.ForceDisable ||
                    pending is ControlCommand.ManualDisable
                )
        ) {
            publishPausedDisablePhase()
        }
    }

    private fun publishPhase() {
        synchronized(phasePublishLock) {
            val phase = when (currentState) {
                SinkState.BYPASS -> SeparationSessionPhase.IDLE
                SinkState.BYPASS_UNSUPPORTED -> SeparationSessionPhase.BYPASS_UNSUPPORTED
                SinkState.PREFILL_WET,
                SinkState.ABSORB_LEAD,
                SinkState.HIDDEN_PREROLL,
                -> if (workerExecutor.isSessionLoading) {
                    SeparationSessionPhase.LOADING_MODEL
                } else {
                    SeparationSessionPhase.PREFILLING
                }

                SinkState.PRIME_DRY -> when {
                    !desiredEnabled -> SeparationSessionPhase.GRACE_UNITY
                    workerExecutor.isSessionLoading -> SeparationSessionPhase.LOADING_MODEL
                    else -> SeparationSessionPhase.PREFILLING
                }

                SinkState.RUN_WET -> SeparationSessionPhase.RUNNING_WET
                SinkState.GRACE_UNITY -> SeparationSessionPhase.GRACE_UNITY
                SinkState.DRAIN_TO_BYPASS -> if (drainTarget == DrainTarget.BYPASS_UNSUPPORTED) {
                    SeparationSessionPhase.BYPASS_UNSUPPORTED
                } else {
                    SeparationSessionPhase.IDLE
                }
            }
            val blocked = isSeparationEffectivelyActive()
            currentPhase = phase
            callbacks.onSessionPhaseChanged(
                phase = phase,
                isAudioOffloadBlocked = blocked,
            )
        }
    }

    // -------------------------------------------------------------------------
    // Outer Intercepting AudioSink.Listener (preserved across renderer swaps)
    // -------------------------------------------------------------------------

    private inner class InterceptingSinkListener : AudioSink.Listener {
        override fun onPositionDiscontinuity() {
            downstreamListener?.onPositionDiscontinuity()
        }

        override fun onPositionAdvancing(playoutStartSystemTimeMs: Long) {
            downstreamListener?.onPositionAdvancing(playoutStartSystemTimeMs)
        }

        override fun onUnderrun(bufferSize: Int, bufferSizeMs: Long, elapsedSinceLastFeedMs: Long) {
            // Upstream network-starvation guard: attribute underrun to throttling if throttling
            // recently held back buffered audio (DefaultAudioSink fires onUnderrun synchronously
            // inside the next handleBuffer() write after waking from throttle).
            val now = clockMs()
            val recentlyThrottled = lastThrottledWallMs != TIME_UNSET_MS &&
                (now - lastThrottledWallMs) <= UNDERRUN_THROTTLE_ATTRIBUTION_WINDOW_MS
            val wasThrottledWithInput =
                (currentState == SinkState.RUN_WET || currentState == SinkState.GRACE_UNITY) &&
                    recentlyThrottled &&
                    dryRing.bufferedLeadFrames > 0
            if (wasThrottledWithInput) {
                calibrator.onUnderrun()
                lastThrottledWallMs = TIME_UNSET_MS
            }
            downstreamListener?.onUnderrun(bufferSize, bufferSizeMs, elapsedSinceLastFeedMs)
        }

        override fun onSkipSilenceEnabledChanged(skipSilenceEnabled: Boolean) {
            downstreamListener?.onSkipSilenceEnabledChanged(skipSilenceEnabled)
        }

        override fun onOffloadBufferEmptying() {
            downstreamListener?.onOffloadBufferEmptying()
        }

        override fun onOffloadBufferFull() {
            downstreamListener?.onOffloadBufferFull()
        }

        override fun onAudioSinkError(audioSinkError: Exception) {
            downstreamListener?.onAudioSinkError(audioSinkError)
        }

        override fun onAudioCapabilitiesChanged() {
            // Real route update (e.g., speaker <-> Bluetooth): re-arm calibration without flushing.
            if (!pausedRefillActive) {
                lastThrottledWallMs = TIME_UNSET_MS
                calibrator.onAudioRouteChanged()
            }
            downstreamListener?.onAudioCapabilitiesChanged()
        }

        override fun onAudioTrackInitialized(audioTrackConfig: AudioSink.AudioTrackConfig) {
            clearPostResumeAdvanceLatch()
            calibrator.onStreamReset()
            downstreamListener?.onAudioTrackInitialized(audioTrackConfig)
        }

        override fun onAudioTrackReleased(audioTrackConfig: AudioSink.AudioTrackConfig) {
            downstreamListener?.onAudioTrackReleased(audioTrackConfig)
        }

        override fun onSilenceSkipped() {
            downstreamListener?.onSilenceSkipped()
        }

        override fun onAudioSessionIdChanged(audioSessionId: Int) {
            downstreamListener?.onAudioSessionIdChanged(audioSessionId)
        }
    }

    internal fun diagnosticTelemetry(): String {
        val innerPos = normalizedInnerPositionUs()
        val diffMs = if (lastWrittenEndPtsUs != DownstreamLatencyCalibrator.TIME_UNSET &&
            innerPos != DownstreamLatencyCalibrator.TIME_UNSET
        ) {
            (lastWrittenEndPtsUs - innerPos) / 1_000L
        } else {
            -1L
        }
        return "state=$currentState calib=${calibrator.isCalibrated} armed=${calibrator.isCalibrationArmed} " +
            "downMs=${calibrator.calibratedDownstreamWallUs / 1_000L} tier=${calibrator.throttleTier} " +
            "calUnderruns=${calibrator.underrunCount} diffMs=$diffMs lead=${dryRing.bufferedLeadFrames}"
    }

    companion object {
        const val DEFAULT_PREFILL_MAX_MS: Long = 60L
        const val DEFAULT_ABSORB_LEAD_WAIT_MAX_MS: Long = 50L
        // Why 300 ms: multi-channel resampled tracks (e.g. 48 kHz 6ch E-AC3) need ~25-38 ms per
        // engine block, so a hidden 5-block pre-roll can reach ~155 ms under load. Keep ample
        // headroom so hidden pre-roll completes wet instead of falling back to a dry segment.
        private const val HIDDEN_PREFILL_MAX_MS: Long = 300L
        private const val HIDDEN_PUMP_POLL_INTERVAL_MS: Long = 2L
        private const val MAX_HIDDEN_PUMP_POLL_TICKS: Int = 200
        private const val OUTPUT_STREAM_OFFSET_EARLY_TOLERANCE_US: Long = 100_000L
        private const val HIDDEN_LEAD_PLAUSIBILITY_SLACK_US: Long = 150_000L
        const val DEFAULT_EOS_HARD_TIMEOUT_MS: Long = 2_000L
        const val DEFAULT_PAUSED_REFILL_TARGET_US: Long = 500_000L
        private const val TARGET_LEAD_AT_44K_FRAMES: Int = BsLocoRgModelContract.BLOCK_SAMPLES * 2 // 8,192
        private const val RESAMPLER_DELAY_MARGIN_FRAMES: Int = 128
        private const val MAX_OUT_CHUNK_FRAMES: Int = 2_048
        private const val MAX_ENCODER_DELAY_COMPENSATION_FRAMES: Int = 8_192
        private const val MAX_INNER_POS_AHEAD_TOLERANCE_US: Long = 50_000L
        private const val TIME_UNSET_MS: Long = Long.MIN_VALUE
        private const val UNDERRUN_THROTTLE_ATTRIBUTION_WINDOW_MS: Long = 1_000L
        private const val OVERLAP_DRY_FALLBACK_HEADROOM_WALL_US: Long = 60_000L
        private const val OVERLAP_DRY_FALLBACK_WAIT_MS: Long = 100L
        private const val RESUME_ADVANCE_CONFIRM_MARGIN_WALL_US: Long = 100_000L
        private const val MIN_RESUME_ADVANCE_CONFIRM_US: Long = 25_000L
        private const val MAX_RESUME_ADVANCE_CONFIRM_US: Long = 300_000L
        private const val INPUT_QUIESCENCE_PUMP_DELAY_MS: Long = 40L
        private const val INPUT_QUIESCENCE_TAIL_FLUSH_DELAY_MS: Long = 120L
        private const val THROTTLE_INNER_STALL_RECOVERY_MS: Long = 300L
        private val EMPTY_FLOATS = FloatArray(0)

        internal fun mapMedia3PcmEncoding(media3Encoding: Int): PcmEncoding? = when (media3Encoding) {
            C.ENCODING_PCM_8BIT -> PcmEncoding.PCM_8BIT
            C.ENCODING_PCM_16BIT -> PcmEncoding.PCM_16BIT
            C.ENCODING_PCM_16BIT_BIG_ENDIAN -> PcmEncoding.PCM_16BIT_BE
            C.ENCODING_PCM_24BIT -> PcmEncoding.PCM_24BIT
            C.ENCODING_PCM_24BIT_BIG_ENDIAN -> PcmEncoding.PCM_24BIT_BE
            C.ENCODING_PCM_32BIT -> PcmEncoding.PCM_32BIT
            C.ENCODING_PCM_32BIT_BIG_ENDIAN -> PcmEncoding.PCM_32BIT_BE
            C.ENCODING_PCM_FLOAT -> PcmEncoding.PCM_FLOAT
            C.ENCODING_PCM_DOUBLE -> PcmEncoding.PCM_64BIT_FLOAT
            else -> null
        }

        internal fun sourceChunkFramesForRate(sampleRateHz: Int): Int {
            if (sampleRateHz == BsLocoRgModelContract.SAMPLE_RATE_HZ) {
                return BsLocoRgModelContract.BLOCK_SAMPLES
            }
            return ceil(
                BsLocoRgModelContract.BLOCK_SAMPLES.toDouble() *
                    sampleRateHz.toDouble() /
                    BsLocoRgModelContract.SAMPLE_RATE_HZ.toDouble(),
            ).toInt()
        }

        internal fun targetLeadFramesForRate(sampleRateHz: Int): Int {
            if (sampleRateHz == BsLocoRgModelContract.SAMPLE_RATE_HZ) {
                return TARGET_LEAD_AT_44K_FRAMES
            }
            return ceil(
                TARGET_LEAD_AT_44K_FRAMES.toDouble() *
                    sampleRateHz.toDouble() /
                    BsLocoRgModelContract.SAMPLE_RATE_HZ.toDouble(),
            ).toInt()
        }

        internal fun totalDelayFramesForRate(sampleRateHz: Int): Int {
            if (sampleRateHz == BsLocoRgModelContract.SAMPLE_RATE_HZ) {
                return BsLocoRgModelContract.TOTAL_DELAY_SAMPLES
            }
            return ceil(
                BsLocoRgModelContract.TOTAL_DELAY_SAMPLES.toDouble() *
                    sampleRateHz.toDouble() /
                    BsLocoRgModelContract.SAMPLE_RATE_HZ.toDouble(),
            ).toInt() + RESAMPLER_DELAY_MARGIN_FRAMES
        }

        internal fun framesToDurationUs(frames: Long, sampleRateHz: Int): Long {
            if (frames <= 0L || sampleRateHz <= 0) return 0L
            return (frames * 1_000_000L) / sampleRateHz.toLong()
        }

        internal fun durationUsToFrames(durationUs: Long, sampleRateHz: Int): Long {
            if (durationUs <= 0L || sampleRateHz <= 0) return 0L
            return ((durationUs.toDouble() * sampleRateHz.toDouble()) / 1_000_000.0).roundToLong()
        }
    }
}
