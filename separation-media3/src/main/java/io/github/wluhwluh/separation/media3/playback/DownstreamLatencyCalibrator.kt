package io.github.wluhwluh.separation.media3.playback

/**
 * Multi-point full-buffer upper-envelope calibrator and adaptive soft-queue throttle controller
 * governing [SourceSeparationAudioSink]'s steady-state write pacing.
 */
internal class DownstreamLatencyCalibrator(
    private val minCalibrationSamples: Int = DEFAULT_MIN_CALIBRATION_SAMPLES,
    private val minCalibrationSpanUs: Long = DEFAULT_MIN_CALIBRATION_SPAN_US,
    private val minAdvancingMarginUs: Long = DEFAULT_MIN_ADVANCING_MARGIN_US,
    private val maxDownstreamWallUs: Long = DEFAULT_MAX_DOWNSTREAM_WALL_US,
    private val initialTargetInnerQueueWallUs: Long = DEFAULT_TARGET_INNER_QUEUE_WALL_US,
    private val relaxedTargetInnerQueueWallUs: Long = DEFAULT_RELAXED_INNER_QUEUE_WALL_US,
    private val underrunBumpWallUs: Long = DEFAULT_UNDERRUN_BUMP_WALL_US,
    private val lowHeadroomThresholdWallUs: Long = DEFAULT_LOW_HEADROOM_THRESHOLD_WALL_US,
    private val minConsecutiveLowHeadroomSamples: Int = DEFAULT_MIN_CONSECUTIVE_LOW_HEADROOM_SAMPLES,
    private val lowHeadroomSampleIntervalUs: Long = DEFAULT_LOW_HEADROOM_SAMPLE_INTERVAL_US,
    private val tierRecoveryDurationUs: Long = DEFAULT_TIER_RECOVERY_DURATION_US,
    private val steadyAudioTrackBufferCapUs: Long = DEFAULT_STEADY_BUFFER_CAP_US,
    private val transitionAudioTrackBufferCapUs: Long = DEFAULT_TRANSITION_BUFFER_CAP_US,
    private val routeSettleDelayUs: Long = DEFAULT_ROUTE_SETTLE_DELAY_US,
) {
    enum class ThrottleTier {
        NORMAL_150MS,
        RELAXED_250MS,
        UNTHROTTLED,
    }

    var isCalibrationArmed: Boolean = true
        private set

    var isCalibrated: Boolean = false
        private set

    var calibratedDownstreamWallUs: Long = 0L
        private set

    var hasStartedAdvancing: Boolean = false
        private set

    var throttleTier: ThrottleTier = ThrottleTier.NORMAL_150MS
        private set

    var underrunCount: Int = 0
        private set

    private var sampleCount: Int = 0
    private var firstSampleWallUs: Long = TIME_UNSET
    private var maxSampleDownstreamWallUs: Long = 0L
    private var sampleFloorWallUs: Long = 0L
    private var needsRouteSettle: Boolean = false
    private var routeSettleStartWallUs: Long = TIME_UNSET
    private var referencePlaybackSpeed: Float = 1.0f
    private var consecutiveLowHeadroomCount: Int = 0
    private var lastLowHeadroomSampleWallUs: Long = TIME_UNSET
    private var stableSinceWallUs: Long = TIME_UNSET
    private var recoveryBackoffExponent: Int = 0
    private var recoveredSinceLastEscalation: Boolean = false

    /** Full session reset when leaving separation completely into `BYPASS`. */
    fun resetSession() {
        resetTierAndRecoveryState()
        calibratedDownstreamWallUs = 0L
        sampleFloorWallUs = 0L
        hasStartedAdvancing = false
        needsRouteSettle = false
        routeSettleStartWallUs = TIME_UNSET
        referencePlaybackSpeed = 1.0f
        armCalibration(keepFloor = false)
    }

    /**
     * Called on same-format `flush()` or `onAudioTrackInitialized()`: clears advancing state and
     * arms fresh full-buffer calibration without discarding the current format's throttle tier.
     */
    fun onStreamReset() {
        hasStartedAdvancing = false
        needsRouteSettle = false
        routeSettleStartWallUs = TIME_UNSET
        resetHeadroomAndStabilityWindow()
        armCalibration(keepFloor = false)
    }

    /**
     * Called when the active PCM format (sample rate, channel count, or encoding) changes or the
     * sink is fully reset: clears format-specific throttle degradation (e.g. a heavy 5.1 track
     * must not leave subsequent stereo tracks permanently pinned to `UNTHROTTLED`) and re-arms
     * fresh full-buffer calibration.
     */
    fun onFormatChanged() {
        resetTierAndRecoveryState()
        onStreamReset()
    }

    /**
     * Called when the active audio output route changes (e.g. speaker, wired headset, Bluetooth):
     * resets route-specific throttle degradation and waits through a brief HAL settle window before
     * sampling the new output route.
     */
    fun onAudioRouteChanged() {
        resetTierAndRecoveryState()
        needsRouteSettle = true
        routeSettleStartWallUs = TIME_UNSET
        armCalibration(keepFloor = false)
    }

    /**
     * Called when playback speed changes (e.g. `1.0x <-> 1.5x`): keeps playback advancing smoothly
     * while waiting through the speed-processor transition before re-sampling downstream latency.
     */
    fun onPlaybackSpeedChanged() {
        needsRouteSettle = true
        routeSettleStartWallUs = TIME_UNSET
        resetHeadroomAndStabilityWindow()
        armCalibration(keepFloor = false)
    }

    /**
     * Speed-aware overload that avoids recalibration storms during continuous micro-step tempo
     * ramps (such as 16 ms DJ/AutoMix BPM sync), while still recalibrating immediately whenever
     * crossing the `1.0x` Sonic bypass boundary or accumulating >= [DEFAULT_SPEED_RECALIBRATION_DELTA]
     * speed drift since the active calibration reference.
     *
     * @return `true` if full settle + recalibration was triggered, `false` if absorbed smoothly.
     */
    fun onPlaybackSpeedChanged(previousSpeed: Float, newSpeed: Float): Boolean {
        val safePrev = if (previousSpeed.isFinite() && previousSpeed > 0f) previousSpeed else 1.0f
        val safeNew = if (newSpeed.isFinite() && newSpeed > 0f) newSpeed else 1.0f
        val wasUnity = kotlin.math.abs(safePrev - 1.0f) <= UNITY_SPEED_EPSILON
        val isUnity = kotlin.math.abs(safeNew - 1.0f) <= UNITY_SPEED_EPSILON
        val crossedUnityBoundary = wasUnity != isUnity
        val cumulativeDelta = kotlin.math.abs(safeNew - referencePlaybackSpeed)
        if (crossedUnityBoundary || cumulativeDelta >= DEFAULT_SPEED_RECALIBRATION_DELTA) {
            referencePlaybackSpeed = safeNew
            onPlaybackSpeedChanged()
            return true
        }
        return false
    }

    /** Updates [hasStartedAdvancing] from the latest `inner.getCurrentPositionUs()` reading. */
    fun observePlaybackPosition(
        firstWrittenPtsUs: Long,
        innerPosUs: Long,
        isPlaying: Boolean,
    ) {
        if (isPlaying && firstWrittenPtsUs != TIME_UNSET && innerPosUs != TIME_UNSET && innerPosUs > firstWrittenPtsUs) {
            hasStartedAdvancing = true
        }
    }

    /**
     * Records a physically-full inner buffer observation (`inner.handleBuffer() == false`).
     * Returns `true` on the exact call that locks the multi-point upper-envelope calibration.
     */
    fun onInnerBufferFull(
        lastWrittenEndPtsUs: Long,
        firstWrittenPtsUs: Long,
        innerPosUs: Long,
        innerBufferSizeUs: Long,
        playbackSpeed: Float,
        isPlaying: Boolean,
        nowWallUs: Long,
    ): Boolean {
        observePlaybackPosition(firstWrittenPtsUs, innerPosUs, isPlaying)
        if (!isPlaying || throttleTier == ThrottleTier.UNTHROTTLED) {
            return false
        }
        if (firstWrittenPtsUs == TIME_UNSET || innerPosUs == TIME_UNSET || innerBufferSizeUs <= 0L) {
            return false
        }
        if (innerPosUs < firstWrittenPtsUs + minAdvancingMarginUs) {
            return false
        }
        if (needsRouteSettle) {
            if (routeSettleStartWallUs == TIME_UNSET) {
                routeSettleStartWallUs = nowWallUs
                return false
            }
            if ((nowWallUs - routeSettleStartWallUs).coerceAtLeast(0L) < routeSettleDelayUs) {
                return false
            }
            needsRouteSettle = false
            routeSettleStartWallUs = TIME_UNSET
        }

        val diffWallUs = computeDiffWallUs(lastWrittenEndPtsUs, innerPosUs, playbackSpeed)
        val downstreamSampleUs = (diffWallUs - innerBufferSizeUs).coerceAtLeast(0L)

        if (!isCalibrationArmed) {
            if (isCalibrated && downstreamSampleUs > calibratedDownstreamWallUs) {
                val raised = downstreamSampleUs.coerceAtMost(maxDownstreamWallUs)
                calibratedDownstreamWallUs = raised
                sampleFloorWallUs = maxOf(sampleFloorWallUs, raised)
            }
            return false
        }

        if (sampleCount == 0) {
            firstSampleWallUs = nowWallUs
            maxSampleDownstreamWallUs = maxOf(sampleFloorWallUs, downstreamSampleUs)
        } else {
            maxSampleDownstreamWallUs = maxOf(maxSampleDownstreamWallUs, downstreamSampleUs)
        }
        sampleCount++

        val spanUs = (nowWallUs - firstSampleWallUs).coerceAtLeast(0L)
        if (sampleCount >= minCalibrationSamples && spanUs >= minCalibrationSpanUs) {
            calibratedDownstreamWallUs = maxSampleDownstreamWallUs.coerceIn(0L, maxDownstreamWallUs)
            referencePlaybackSpeed = if (playbackSpeed.isFinite() && playbackSpeed > 0f) playbackSpeed else 1.0f
            isCalibrationArmed = false
            isCalibrated = true
            return true
        }
        return false
    }

    /**
     * Evaluates whether steady-state writes to `inner` should pause to preserve slider
     * responsiveness without starving the hardware `AudioTrack`.
     */
    fun shouldThrottle(
        lastWrittenEndPtsUs: Long,
        firstWrittenPtsUs: Long,
        innerPosUs: Long,
        playbackSpeed: Float,
        isPlaying: Boolean,
        nowWallUs: Long = TIME_UNSET,
    ): Boolean {
        observePlaybackPosition(firstWrittenPtsUs, innerPosUs, isPlaying)
        if (!isPlaying || !hasStartedAdvancing || innerPosUs == TIME_UNSET) {
            if (!isPlaying) {
                resetHeadroomAndStabilityWindow()
            }
            return false
        }
        val targetQueueUs = currentTargetInnerQueueWallUs()
        if (targetQueueUs == null) {
            // Allow gradual recovery out of UNTHROTTLED after sustained clean playback.
            maybeRecoverThrottleTier(nowWallUs)
            return false
        }
        if (!isCalibrated || isCalibrationArmed) {
            return false
        }

        val diffWallUs = computeDiffWallUs(lastWrittenEndPtsUs, innerPosUs, playbackSpeed)
        val estimatedInnerQueueUs = diffWallUs - calibratedDownstreamWallUs
        if (estimatedInnerQueueUs < lowHeadroomThresholdWallUs) {
            // Always allow the write immediately on low headroom, but require multiple spaced
            // consecutive observations before relaxing throttleTier so a single timestamp jitter
            // spike or tight chunk loop cannot permanently pin the session to UNTHROTTLED.
            stableSinceWallUs = TIME_UNSET
            recordLowHeadroomSample(nowWallUs)
            return false
        }
        consecutiveLowHeadroomCount = 0
        lastLowHeadroomSampleWallUs = TIME_UNSET
        maybeRecoverThrottleTier(nowWallUs)
        val activeTargetQueueUs = currentTargetInnerQueueWallUs() ?: return false
        return diffWallUs >= calibratedDownstreamWallUs + activeTargetQueueUs
    }

    /**
     * Self-heals upon an unexpected `AudioSink.Listener.onUnderrun()` callback.
     */
    fun onUnderrun() {
        underrunCount++
        resetHeadroomAndStabilityWindow()
        val bumped = (calibratedDownstreamWallUs + underrunBumpWallUs).coerceAtMost(maxDownstreamWallUs)
        calibratedDownstreamWallUs = bumped
        sampleFloorWallUs = bumped

        if (underrunCount >= 2) {
            escalateThrottleTier()
        }
        if (throttleTier != ThrottleTier.UNTHROTTLED) {
            armCalibration(keepFloor = true)
        } else {
            isCalibrationArmed = false
            isCalibrated = false
        }
    }

    /** Returns the active soft inner queue target in wall microseconds, or `null` when unthrottled. */
    fun currentTargetInnerQueueWallUs(): Long? = when (throttleTier) {
        ThrottleTier.NORMAL_150MS -> initialTargetInnerQueueWallUs
        ThrottleTier.RELAXED_250MS -> relaxedTargetInnerQueueWallUs
        ThrottleTier.UNTHROTTLED -> null
    }

    /**
     * Computes the `getAudioTrackBufferSizeUs()` value reported to Media3's renderers to tune
     * wake-up cadence without modifying the global `DefaultAudioTrackBufferSizeProvider`.
     */
    fun effectiveAudioTrackBufferSizeUs(
        innerBufferSizeUs: Long,
        isSteadyThrottledPhase: Boolean,
        isTransitionPhase: Boolean,
    ): Long {
        if (isTransitionPhase) {
            return if (innerBufferSizeUs > 0L) {
                minOf(innerBufferSizeUs, transitionAudioTrackBufferCapUs)
            } else {
                transitionAudioTrackBufferCapUs
            }
        }
        if (isSteadyThrottledPhase && hasStartedAdvancing && throttleTier != ThrottleTier.UNTHROTTLED) {
            return if (innerBufferSizeUs > 0L) {
                minOf(innerBufferSizeUs, steadyAudioTrackBufferCapUs)
            } else {
                steadyAudioTrackBufferCapUs
            }
        }
        return innerBufferSizeUs
    }

    private fun armCalibration(keepFloor: Boolean) {
        isCalibrationArmed = true
        isCalibrated = false
        sampleCount = 0
        firstSampleWallUs = TIME_UNSET
        maxSampleDownstreamWallUs = if (keepFloor) sampleFloorWallUs else 0L
        if (!keepFloor) {
            sampleFloorWallUs = 0L
        }
    }

    private fun resetHeadroomAndStabilityWindow() {
        consecutiveLowHeadroomCount = 0
        lastLowHeadroomSampleWallUs = TIME_UNSET
        stableSinceWallUs = TIME_UNSET
    }

    private fun resetTierAndRecoveryState() {
        throttleTier = ThrottleTier.NORMAL_150MS
        underrunCount = 0
        recoveryBackoffExponent = 0
        recoveredSinceLastEscalation = false
        resetHeadroomAndStabilityWindow()
    }

    private fun recordLowHeadroomSample(nowWallUs: Long) {
        if (nowWallUs != TIME_UNSET && lastLowHeadroomSampleWallUs != TIME_UNSET) {
            val elapsedUs = (nowWallUs - lastLowHeadroomSampleWallUs).coerceAtLeast(0L)
            if (elapsedUs < lowHeadroomSampleIntervalUs) {
                return
            }
        }
        lastLowHeadroomSampleWallUs = nowWallUs
        consecutiveLowHeadroomCount++
        if (consecutiveLowHeadroomCount >= minConsecutiveLowHeadroomSamples) {
            escalateThrottleTier()
        }
    }

    private fun maybeRecoverThrottleTier(nowWallUs: Long) {
        if (throttleTier == ThrottleTier.NORMAL_150MS || nowWallUs == TIME_UNSET || tierRecoveryDurationUs <= 0L) {
            stableSinceWallUs = TIME_UNSET
            return
        }
        if (stableSinceWallUs == TIME_UNSET) {
            stableSinceWallUs = nowWallUs
            return
        }
        val requiredUs = tierRecoveryDurationUs shl recoveryBackoffExponent
        if ((nowWallUs - stableSinceWallUs).coerceAtLeast(0L) < requiredUs) {
            return
        }
        when (throttleTier) {
            ThrottleTier.UNTHROTTLED -> {
                throttleTier = ThrottleTier.RELAXED_250MS
                // Re-measure downstream latency before resuming throttling after UNTHROTTLED.
                armCalibration(keepFloor = false)
            }

            ThrottleTier.RELAXED_250MS -> {
                throttleTier = ThrottleTier.NORMAL_150MS
            }

            ThrottleTier.NORMAL_150MS -> Unit
        }
        recoveredSinceLastEscalation = true
        resetHeadroomAndStabilityWindow()
    }

    private fun escalateThrottleTier() {
        if (recoveredSinceLastEscalation) {
            recoveryBackoffExponent = (recoveryBackoffExponent + 1).coerceAtMost(MAX_RECOVERY_BACKOFF_EXPONENT)
            recoveredSinceLastEscalation = false
        }
        consecutiveLowHeadroomCount = 0
        stableSinceWallUs = TIME_UNSET
        throttleTier = when (throttleTier) {
            ThrottleTier.NORMAL_150MS -> ThrottleTier.RELAXED_250MS
            ThrottleTier.RELAXED_250MS -> {
                isCalibrationArmed = false
                isCalibrated = false
                ThrottleTier.UNTHROTTLED
            }

            ThrottleTier.UNTHROTTLED -> ThrottleTier.UNTHROTTLED
        }
    }

    companion object {
        /** Matches Media3 `C.TIME_UNSET` without coupling this primitive to Media3 classes. */
        const val TIME_UNSET: Long = Long.MIN_VALUE + 1L

        const val DEFAULT_MIN_CALIBRATION_SAMPLES: Int = 4
        const val DEFAULT_MIN_CALIBRATION_SPAN_US: Long = 600_000L
        const val DEFAULT_MIN_ADVANCING_MARGIN_US: Long = 450_000L
        const val DEFAULT_ROUTE_SETTLE_DELAY_US: Long = 350_000L
        const val DEFAULT_MAX_DOWNSTREAM_WALL_US: Long = 600_000L
        const val DEFAULT_TARGET_INNER_QUEUE_WALL_US: Long = 150_000L
        const val DEFAULT_RELAXED_INNER_QUEUE_WALL_US: Long = 250_000L
        const val DEFAULT_UNDERRUN_BUMP_WALL_US: Long = 80_000L
        const val DEFAULT_LOW_HEADROOM_THRESHOLD_WALL_US: Long = 30_000L
        const val DEFAULT_MIN_CONSECUTIVE_LOW_HEADROOM_SAMPLES: Int = 3
        const val DEFAULT_LOW_HEADROOM_SAMPLE_INTERVAL_US: Long = 100_000L
        const val DEFAULT_TIER_RECOVERY_DURATION_US: Long = 30_000_000L
        const val DEFAULT_STEADY_BUFFER_CAP_US: Long = 40_000L
        const val DEFAULT_TRANSITION_BUFFER_CAP_US: Long = 20_000L
        const val DEFAULT_SPEED_RECALIBRATION_DELTA: Float = 0.05f
        private const val MAX_RECOVERY_BACKOFF_EXPONENT: Int = 4
        private const val UNITY_SPEED_EPSILON: Float = 1e-4f
        private const val MIN_PLAYBACK_SPEED: Float = 0.1f

        fun computeDiffWallUs(
            lastWrittenEndPtsUs: Long,
            innerPosUs: Long,
            playbackSpeed: Float,
        ): Long {
            val diffMediaUs = (lastWrittenEndPtsUs - innerPosUs).coerceAtLeast(0L)
            val safeSpeed = if (playbackSpeed.isFinite()) {
                playbackSpeed.coerceAtLeast(MIN_PLAYBACK_SPEED)
            } else {
                1.0f
            }
            return (diffMediaUs.toDouble() / safeSpeed.toDouble()).toLong()
        }
    }
}
