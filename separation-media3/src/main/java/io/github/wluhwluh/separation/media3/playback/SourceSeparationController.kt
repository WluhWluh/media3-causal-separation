package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.media3.model.SourceSeparationState
import kotlinx.coroutines.flow.StateFlow

/**
 * Headless UI-agnostic controller contract for real-time vocal/accompaniment source separation.
 */
interface SourceSeparationController {
    /** Observable headless state combining playback and persisted blend state. */
    val state: StateFlow<SourceSeparationState>

    /** Enables separation or manually disables it into the grace window. */
    fun setEnabled(enabled: Boolean)

    /** Applies a live mix-slider drag preview without writing to persistent storage. */
    fun previewBlend(blend: Float)

    /** Commits a final mix-slider value to both playback and persistent storage. */
    fun commitBlend(blend: Float)

    /** Resets the mix slider to unity balance (`0.5f`) and persists it. */
    fun resetBlend()

    /** Immediately disables separation and releases the active session without grace delay. */
    fun forceDisableNow()

    /** Releases internal coroutines and subscriptions held by this controller. */
    fun close() {}
}
