package io.github.wluhwluh.separation.media3.playback

/**
 * Thread-safe SPSC frame-indexed ring buffer holding unmixed `(vocal, accomp)` float stems
 * produced by the separation worker thread and consumed on the ExoPlayer audio thread.
 *
 * When configured with [retainedTailFrames] > 0, consumed frames in
 * `[max(streamStartFrame, readCursorFrame - retainedTailFrames), readCursorFrame)` remain
 * physically protected from producer overwrites so paused blend/disable actions can re-mix
 * unplayed downstream AudioTrack frames in memory without resetting causal model caches.
 */
internal class WetStemRingBuffer {

    enum class WriteStatus {
        WRITTEN,
        STALE_GENERATION,
        BUFFER_FULL,
    }

    private val lock = Any()

    private var vocalRing: FloatArray = EMPTY_FLOATS
    private var accompRing: FloatArray = EMPTY_FLOATS
    private var channelCount: Int = 0
    private var retainedTailFrames: Int = 0
    private var capacityFrames: Int = 0
    private var activeGeneration: Long = 0L

    // Logical stream origin & valid ranges in absolute source frame coordinates:
    // - Unread producer lead: [readCursorFrame, writeCursorFrame)
    // - Retained consumed tail: [oldestRetainedFrameLocked(), readCursorFrame)
    private var streamStartFrame: Long = 0L
    private var readCursorFrame: Long = 0L
    private var writeCursorFrame: Long = 0L

    /**
     * Configures (or reconfigures) backing arrays for [channelCount], [capacityFrames] of unread
     * producer lead, and [retainedTailFrames] of post-read tail retention, binding the ring to
     * [generation] starting at absolute frame [startFrame].
     */
    fun configure(
        channelCount: Int,
        capacityFrames: Int,
        generation: Long,
        startFrame: Long = 0L,
        retainedTailFrames: Int = 0,
    ) {
        require(channelCount > 0) { "channelCount must be > 0, got $channelCount" }
        require(capacityFrames > 0) { "capacityFrames must be > 0, got $capacityFrames" }
        require(startFrame >= 0L) { "startFrame must be >= 0, got $startFrame" }
        require(retainedTailFrames >= 0) { "retainedTailFrames must be >= 0, got $retainedTailFrames" }

        val totalCapacity = Math.addExact(capacityFrames, retainedTailFrames)
        val requiredFloats = Math.multiplyExact(totalCapacity, channelCount)
        synchronized(lock) {
            if (vocalRing.size < requiredFloats) {
                vocalRing = FloatArray(requiredFloats)
                accompRing = FloatArray(requiredFloats)
            }
            this.channelCount = channelCount
            this.retainedTailFrames = retainedTailFrames
            this.capacityFrames = totalCapacity
            this.activeGeneration = generation
            this.streamStartFrame = startFrame
            this.readCursorFrame = startFrame
            this.writeCursorFrame = startFrame
        }
    }

    /**
     * Atomically switches to [newGeneration] and resets logical frame cursors to [startFrame]
     * without reallocating backing buffers. Any in-flight writes from older generations are dropped.
     */
    fun resetForGeneration(newGeneration: Long, startFrame: Long = 0L) {
        require(startFrame >= 0L) { "startFrame must be >= 0, got $startFrame" }
        synchronized(lock) {
            activeGeneration = newGeneration
            streamStartFrame = startFrame
            readCursorFrame = startFrame
            writeCursorFrame = startFrame
        }
    }

    /**
     * Appends [frameCount] aligned `(vocal, accomp)` frames emitted for [generation].
     * Preserves both unread frames and the configured consumed tail if free capacity is insufficient.
     */
    fun writeStems(
        generation: Long,
        vocalInterleaved: FloatArray,
        accompInterleaved: FloatArray,
        frameCount: Int,
        srcOffsetFrames: Int = 0,
    ): WriteStatus {
        if (frameCount <= 0) return WriteStatus.WRITTEN
        synchronized(lock) {
            if (generation != activeGeneration) return WriteStatus.STALE_GENERATION
            val ch = channelCount
            if (ch <= 0 || capacityFrames <= 0) return WriteStatus.STALE_GENERATION

            val requiredSrcFloats = (srcOffsetFrames + frameCount) * ch
            require(srcOffsetFrames >= 0 && vocalInterleaved.size >= requiredSrcFloats && accompInterleaved.size >= requiredSrcFloats) {
                "Stem input bounds exceeded: offsetFrames=$srcOffsetFrames, frameCount=$frameCount, ch=$ch"
            }

            val oldestProtected = oldestRetainedFrameLocked()
            val occupied = (writeCursorFrame - oldestProtected).toInt()
            val freeFrames = capacityFrames - occupied
            if (frameCount > freeFrames) {
                return WriteStatus.BUFFER_FULL
            }

            val writePos = frameToSlot(writeCursorFrame)
            val firstFrames = minOf(frameCount, capacityFrames - writePos)
            val srcStartFloat = srcOffsetFrames * ch
            System.arraycopy(vocalInterleaved, srcStartFloat, vocalRing, writePos * ch, firstFrames * ch)
            System.arraycopy(accompInterleaved, srcStartFloat, accompRing, writePos * ch, firstFrames * ch)

            val secondFrames = frameCount - firstFrames
            if (secondFrames > 0) {
                val secondSrcFloat = (srcOffsetFrames + firstFrames) * ch
                System.arraycopy(vocalInterleaved, secondSrcFloat, vocalRing, 0, secondFrames * ch)
                System.arraycopy(accompInterleaved, secondSrcFloat, accompRing, 0, secondFrames * ch)
            }

            writeCursorFrame += frameCount.toLong()
            return WriteStatus.WRITTEN
        }
    }

    /**
     * Returns the current wet ready frontier `R` for [generation], or `-1L` if [generation] is stale.
     */
    fun wetReadyCursor(generation: Long): Long = synchronized(lock) {
        if (generation != activeGeneration) -1L else writeCursorFrame
    }

    /**
     * Returns how many additional frames can currently be written for [generation] without
     * overwriting unread frames or the retained consumed tail, or `0` if [generation] is stale.
     */
    fun freeFrames(generation: Long): Int = synchronized(lock) {
        if (generation != activeGeneration || channelCount <= 0 || capacityFrames <= 0) return 0
        val oldestProtected = oldestRetainedFrameLocked()
        val occupied = (writeCursorFrame - oldestProtected).coerceIn(0L, capacityFrames.toLong()).toInt()
        (capacityFrames - occupied).coerceAtLeast(0)
    }

    /** Returns the configured unread producer lead capacity excluding [retainedTailFrames]. */
    fun unreadCapacityFrames(): Int = synchronized(lock) {
        (capacityFrames - retainedTailFrames).coerceAtLeast(0)
    }

    /**
     * Returns whether the entire half-open frame range `[startFrame, endFrameExclusive)` is still
     * physically retained for [generation] (including consumed frames inside the retained tail).
     */
    fun hasRetainedRange(
        generation: Long,
        startFrame: Long,
        endFrameExclusive: Long,
    ): Boolean = synchronized(lock) {
        if (generation != activeGeneration) return false
        if (channelCount <= 0 || capacityFrames <= 0) return false
        if (startFrame > endFrameExclusive) return false
        startFrame >= oldestRetainedFrameLocked() && endFrameExclusive <= writeCursorFrame
    }

    /**
     * Returns how many contiguous wet frames are ready starting at [startFrame] for [generation].
     * Returns `0` if [generation] is stale or [startFrame] lies outside `[oldestRetained, writeCursor)`.
     */
    fun availableFramesFrom(generation: Long, startFrame: Long): Int = synchronized(lock) {
        if (generation != activeGeneration) return 0
        if (startFrame < oldestRetainedFrameLocked() || startFrame >= writeCursorFrame) return 0
        (writeCursorFrame - startFrame).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    }

    /**
     * Copies up to [maxFrames] aligned `(vocal, accomp)` frames starting at [startFrame] into
     * [outVocal] and [outAccomp] (from index 0). Optionally advances `readCursorFrame` monotonically
     * past the copied frames when [advanceReadCursor] is `true`. Returns the frame count copied.
     */
    fun readStems(
        generation: Long,
        startFrame: Long,
        maxFrames: Int,
        outVocal: FloatArray,
        outAccomp: FloatArray,
        advanceReadCursor: Boolean = true,
    ): Int {
        if (maxFrames <= 0) return 0
        synchronized(lock) {
            if (generation != activeGeneration) return 0
            val ch = channelCount
            if (ch <= 0 || capacityFrames <= 0) return 0
            if (startFrame < oldestRetainedFrameLocked() || startFrame >= writeCursorFrame) return 0

            val available = (writeCursorFrame - startFrame).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            val outCapFrames = minOf(outVocal.size, outAccomp.size) / ch
            val count = minOf(maxFrames, available, outCapFrames)
            if (count <= 0) return 0

            val readPos = frameToSlot(startFrame)
            val firstFrames = minOf(count, capacityFrames - readPos)
            System.arraycopy(vocalRing, readPos * ch, outVocal, 0, firstFrames * ch)
            System.arraycopy(accompRing, readPos * ch, outAccomp, 0, firstFrames * ch)

            val secondFrames = count - firstFrames
            if (secondFrames > 0) {
                System.arraycopy(vocalRing, 0, outVocal, firstFrames * ch, secondFrames * ch)
                System.arraycopy(accompRing, 0, outAccomp, firstFrames * ch, secondFrames * ch)
            }

            if (advanceReadCursor) {
                val nextRead = startFrame + count.toLong()
                if (nextRead > readCursorFrame) {
                    readCursorFrame = nextRead
                }
            }
            return count
        }
    }

    /**
     * Advances the read cursor to at least [newReadCursorFrame] (clamped to `writeCursorFrame`) so
     * frames already played as dry audio are freed for the producer.
     */
    fun advanceReadCursorTo(generation: Long, newReadCursorFrame: Long) {
        synchronized(lock) {
            if (generation != activeGeneration) return
            if (newReadCursorFrame > readCursorFrame) {
                readCursorFrame = minOf(newReadCursorFrame, writeCursorFrame)
            }
        }
    }

    private fun oldestRetainedFrameLocked(): Long {
        return maxOf(streamStartFrame, readCursorFrame - retainedTailFrames.toLong())
    }

    private fun frameToSlot(frameIndex: Long): Int {
        return (frameIndex % capacityFrames.toLong()).toInt()
    }

    companion object {
        private const val DEFAULT_CAPACITY_WINDOW_MS = 800L
        private const val MIN_CAPACITY_FRAMES = 16_384
        private const val DEFAULT_RETAINED_TAIL_WINDOW_MS = 1_000L
        private const val MIN_RETAINED_TAIL_FRAMES = 44_100
        private val EMPTY_FLOATS = FloatArray(0)

        fun defaultCapacityFrames(sampleRateHz: Int): Int {
            val scaled = ((sampleRateHz.toLong() * DEFAULT_CAPACITY_WINDOW_MS) / 1_000L).toInt()
            return maxOf(MIN_CAPACITY_FRAMES, scaled)
        }

        fun defaultRetainedTailFrames(sampleRateHz: Int): Int {
            val scaled = ((sampleRateHz.toLong() * DEFAULT_RETAINED_TAIL_WINDOW_MS) / 1_000L).toInt()
            return maxOf(MIN_RETAINED_TAIL_FRAMES, scaled)
        }
    }
}
