package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.core.model.BlockProcessMetrics
import io.github.wluhwluh.separation.core.model.CausalBand5ModelContract
import kotlin.math.roundToInt

/**
 * Thread-safe consecutive real-time overload tracker (`K = 5` blocks by default after a brief
 * cold-start warmup window) and smoothed per-block performance load estimator.
 */
internal class SeparationOverloadTracker(
    private val consecutiveLimit: Int = DEFAULT_CONSECUTIVE_LIMIT,
    private val warmupBlocks: Int = DEFAULT_WARMUP_BLOCKS,
    private val isOverloadSuppressed: () -> Boolean = { false },
) {
    init {
        require(consecutiveLimit > 0) { "consecutiveLimit must be > 0, got $consecutiveLimit" }
        require(warmupBlocks >= 0) { "warmupBlocks must be >= 0, got $warmupBlocks" }
    }

    private var processedBlockCount: Int = 0
    private var consecutiveSlowBlockCount: Int = 0
    private var consecutiveWetUnderrunCount: Int = 0
    private var wasOverloadSuppressed: Boolean = false
    private var emaLoadPercent: Double = Double.NaN

    @Volatile
    var isWarmupComplete: Boolean = (warmupBlocks == 0)
        private set

    @Volatile
    var consecutiveOverloadCount: Int = 0
        private set

    @Volatile
    var lastEffectiveBudgetMs: Double = NOMINAL_BLOCK_DURATION_MS
        private set

    @Volatile
    var lastElapsedMs: Double = 0.0
        private set

    @Volatile
    var smoothedLoadPercent: Int? = null
        private set

    /**
     * Evaluates one processed inference block against the speed-adjusted real-time budget.
     * Returns `true` once [consecutiveOverloadCount] reaches [consecutiveLimit].
     */
    @Synchronized
    fun recordBlock(metrics: BlockProcessMetrics, playbackSpeed: Float = 1.0f): Boolean {
        syncSuppressionBoundaryLocked()
        val budgetMs = effectiveBlockBudgetMs(playbackSpeed)
        lastEffectiveBudgetMs = budgetMs
        lastElapsedMs = metrics.elapsedMs
        updateSmoothedLoadPercentLocked(metrics.elapsedMs, budgetMs)
        processedBlockCount++
        val warmupDone = processedBlockCount > warmupBlocks
        isWarmupComplete = processedBlockCount >= warmupBlocks
        if (!warmupDone) {
            consecutiveSlowBlockCount = 0
        } else if (metrics.elapsedMs > budgetMs) {
            consecutiveSlowBlockCount++
        } else {
            consecutiveSlowBlockCount = 0
        }
        consecutiveOverloadCount = maxOf(consecutiveSlowBlockCount, consecutiveWetUnderrunCount)
        return consecutiveSlowBlockCount >= consecutiveLimit
    }

    /**
     * Records a post-prefill wet underrun (`R < W`) observed on the audio thread.
     * Returns `true` once [consecutiveOverloadCount] reaches [consecutiveLimit].
     */
    @Synchronized
    fun recordWetUnderrun(playbackSpeed: Float = 1.0f): Boolean {
        syncSuppressionBoundaryLocked()
        if (!isWarmupComplete) return false
        lastEffectiveBudgetMs = effectiveBlockBudgetMs(playbackSpeed)
        consecutiveWetUnderrunCount++
        consecutiveOverloadCount = maxOf(consecutiveSlowBlockCount, consecutiveWetUnderrunCount)
        return consecutiveWetUnderrunCount >= consecutiveLimit
    }

    /**
     * Clears the audio-thread wet-underrun streak after a healthy wet output write without
     * erasing the background worker's consecutive slow-block timing streak.
     */
    @Synchronized
    fun recordHealthyOutput() {
        consecutiveWetUnderrunCount = 0
        consecutiveOverloadCount = consecutiveSlowBlockCount
    }

    /** Clears consecutive overload streaks without losing warmup state or smoothed load telemetry. */
    @Synchronized
    fun clearOverloadStreaks() {
        clearOverloadStreaksLocked()
    }

    /** Resets all counters and smoothed load estimates on format switch or session restart. */
    @Synchronized
    fun reset() {
        processedBlockCount = 0
        isWarmupComplete = (warmupBlocks == 0)
        clearOverloadStreaksLocked()
        wasOverloadSuppressed = false
        lastEffectiveBudgetMs = NOMINAL_BLOCK_DURATION_MS
        lastElapsedMs = 0.0
        emaLoadPercent = Double.NaN
        smoothedLoadPercent = null
    }

    private fun syncSuppressionBoundaryLocked() {
        val suppressed = isOverloadSuppressed()
        if (wasOverloadSuppressed && !suppressed) {
            // Why reset on exit: discard partial or full slow-block/underrun streaks gathered
            // during an overlapping crossfade or its post-overlap grace window so single-deck
            // auto-disable requires a full fresh K-block run after the transition settles.
            clearOverloadStreaksLocked()
        }
        wasOverloadSuppressed = suppressed
    }

    private fun clearOverloadStreaksLocked() {
        consecutiveSlowBlockCount = 0
        consecutiveWetUnderrunCount = 0
        consecutiveOverloadCount = 0
    }

    private fun updateSmoothedLoadPercentLocked(elapsedMs: Double, budgetMs: Double) {
        if (!elapsedMs.isFinite() || !budgetMs.isFinite() || budgetMs <= 0.0) return
        val instantLoad = ((elapsedMs / budgetMs) * 100.0).coerceAtLeast(0.0)
        val updated = if (emaLoadPercent.isNaN()) {
            instantLoad
        } else {
            LOAD_EMA_ALPHA * instantLoad + (1.0 - LOAD_EMA_ALPHA) * emaLoadPercent
        }
        emaLoadPercent = updated
        smoothedLoadPercent = updated.roundToInt().coerceAtLeast(0)
    }

    companion object {
        const val DEFAULT_CONSECUTIVE_LIMIT: Int = 5
        const val DEFAULT_WARMUP_BLOCKS: Int = 6
        const val LOAD_EMA_ALPHA: Double = 0.25
        const val NOMINAL_BLOCK_DURATION_MS: Double =
            CausalBand5ModelContract.BLOCK_SAMPLES.toDouble() * 1_000.0 /
                CausalBand5ModelContract.SAMPLE_RATE_HZ.toDouble()

        fun effectiveBlockBudgetMs(playbackSpeed: Float): Double {
            val clampedSpeed = if (playbackSpeed.isFinite() && playbackSpeed > 1.0f) {
                playbackSpeed.toDouble()
            } else {
                1.0
            }
            return NOMINAL_BLOCK_DURATION_MS / clampedSpeed
        }
    }
}
