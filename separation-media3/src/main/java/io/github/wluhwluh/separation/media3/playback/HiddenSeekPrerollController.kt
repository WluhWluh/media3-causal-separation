package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract

/**
 * Coordinates one manual seek's hidden pre-roll between the host's `Player` wrapper and the
 * separation [SourceSeparationAudioSink].
 *
 * Why this bridge exists instead of shifting Media3's `MediaPeriod`: MediaCodecAudioRenderer marks
 * decoded buffers whose PTS is earlier than its renderer reset position as decode-only and never
 * delivers them to the `AudioSink`. The host therefore seeks the raw player to [rawSeekTargetMs]
 * while exposing [targetPositionMs] to UI/MediaSession, and the sink consumes the real decoded
 * lead-in before writing the first target-aligned buffer.
 */
internal class HiddenSeekPrerollController {
    data class Request(
        val token: Long,
        val targetPositionUs: Long,
        val rawSeekTargetMs: Long,
        val trackKey: String?,
    )

    private val lock = Any()
    private var nextToken: Long = 0L
    private var pending: Request? = null
    private var displayToken: Long? = null
    private val observedFrameDurationUsByTrack = LinkedHashMap<String, Long>()

    fun arm(targetPositionMs: Long, trackKey: String? = null): Request? {
        if (targetPositionMs < MIN_TARGET_POSITION_MS) return null
        synchronized(lock) {
            val learnedFrameDurationUs = trackKey?.let { observedFrameDurationUsByTrack[it] } ?: 0L
            val desiredOffsetMs = if (learnedFrameDurationUs > 0L) {
                // Why adapt after the first seek: the raw seek only needs enough lead to survive
                // one codec-frame quantization step plus the 3-block + WOLA model history. The
                // conservative 520 ms default often spans 5-6 engine blocks; measured frame
                // duration shrinks the offset to 4-5 blocks while keeping lead >= 13,824 frames.
                val offsetUs = REQUIRED_PREROLL_US + learnedFrameDurationUs + ADAPTIVE_SAFETY_US
                (offsetUs + 999L) / 1_000L
            } else {
                RAW_SEEK_OFFSET_MS
            }
            val offsetMs = minOf(desiredOffsetMs, targetPositionMs)
            val request = Request(
                token = ++nextToken,
                targetPositionUs = targetPositionMs * 1_000L,
                rawSeekTargetMs = (targetPositionMs - offsetMs).coerceAtLeast(0L),
                trackKey = trackKey,
            )
            pending = request
            // Keep the host's logical position masked from the instant the seek is armed until the
            // sink transitions to target-aligned output; raw ExoPlayer may still report the old
            // position briefly (especially for backward seeks) before its seek takes effect.
            displayToken = request.token
            return request
        }
    }

    /**
     * Records the largest decoded PCM buffer duration observed for [trackKey]. Encoded audio
     * frames reach the sink as one decoded packet, so the maximum observed duration bounds the
     * next seek's frame-snapping delay in [arm].
     */
    fun noteObservedFrameDuration(trackKey: String?, frameDurationUs: Long) {
        if (trackKey.isNullOrEmpty() || frameDurationUs <= 0L) return
        if (frameDurationUs > MAX_TRACKED_FRAME_DURATION_US) return
        synchronized(lock) {
            val previous = observedFrameDurationUsByTrack[trackKey]
            if (previous == null || frameDurationUs > previous) {
                observedFrameDurationUsByTrack.remove(trackKey)
                observedFrameDurationUsByTrack[trackKey] = frameDurationUs
                while (observedFrameDurationUsByTrack.size > MAX_TRACKED_TRACKS) {
                    val iterator = observedFrameDurationUsByTrack.keys.iterator()
                    if (!iterator.hasNext()) break
                    iterator.next()
                    iterator.remove()
                }
            }
        }
    }

    fun markDisplayCompleted(token: Long) {
        synchronized(lock) {
            if (displayToken == token) {
                displayToken = null
            }
        }
    }

    fun isDisplayActive(): Boolean = synchronized(lock) { displayToken != null }

    fun takeForFlush(): Request? = synchronized(lock) { pending }

    fun isPending(token: Long): Boolean = synchronized(lock) { pending?.token == token }

    fun finish(token: Long) {
        synchronized(lock) {
            if (pending?.token == token) {
                pending = null
            }
        }
    }

    fun cancel() {
        synchronized(lock) {
            pending = null
            displayToken = null
        }
    }

    companion object {
        // 3 full model blocks + the WOLA + L=4 lookahead delay at the canonical 44.1 kHz rate.
        const val MODEL_PREROLL_FRAMES_44K: Int =
            BsLocoRgModelContract.BLOCK_SAMPLES * 3 + BsLocoRgModelContract.TOTAL_DELAY_SAMPLES

        // 15,872 samples @ 44.1 kHz is 359.91 ms, rounded up to whole milliseconds.
        const val MIN_TARGET_POSITION_MS: Long = 360L

        private val REQUIRED_PREROLL_US: Long =
            (MODEL_PREROLL_FRAMES_44K.toLong() * 1_000_000L + 44_099L) / 44_100L
        private const val ADAPTIVE_SAFETY_US: Long = 8_000L
        private const val MAX_TRACKED_FRAME_DURATION_US: Long = 500_000L
        private const val MAX_TRACKED_TRACKS: Int = 32

        // Why 570 ms for the first seek on a track rather than the bare ~360 ms model pre-roll:
        // ExoPlayer/Media3 seeks to the next whole codec frame at or after the raw target (FLAC
        // blocks can be up to 4608 samples ≈105 ms, or rarely 8192 ≈186 ms), and the renderer only
        // delivers complete buffers. Without a measured frame duration the extra headroom
        // guarantees >= 15,872 pre-roll frames. Subsequent seeks use the observed frame duration
        // to trim this down while staying below the 900 ms dry-ring lead capacity.
        const val RAW_SEEK_OFFSET_MS: Long = 570L
    }
}
