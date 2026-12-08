package io.github.wluhwluh.separation.media3.playback

import android.net.Uri
import io.github.wluhwluh.separation.media3.model.SourceSeparationState
import kotlinx.coroutines.flow.StateFlow

/**
 * Headless UI-agnostic controller contract for real-time vocal/accompaniment source separation.
 */
interface SourceSeparationController {
    /** Observable headless state combining playback, model, and persisted blend state. */
    val state: StateFlow<SourceSeparationState>

    /** Enables separation when the model is ready, or manually disables it into the grace window. */
    fun setEnabled(enabled: Boolean)

    /** Applies a live mix-slider drag preview without writing to persistent storage. */
    fun previewBlend(blend: Float)

    /** Commits a final mix-slider value to both playback and persistent storage. */
    fun commitBlend(blend: Float)

    /** Resets the mix slider to unity balance (`0.5f`) and persists it. */
    fun resetBlend()

    /** Immediately disables separation and releases the active session without grace delay. */
    fun forceDisableNow()

    /** Re-inspects local model storage off the main thread. */
    fun refreshModelState()

    /** Starts downloading the host-configured pinned release model artifact. */
    fun downloadOfficialModel()

    /** Starts downloading a custom model artifact directly from a user-provided URL. */
    fun downloadModelFromUrl(url: String)

    /** Imports a user-selected local `.tflite` model via Storage Access Framework. */
    fun importLocalModel(uri: Uri)

    /** Cancels any in-flight model download or local import. */
    fun cancelModelTransfer()

    /** Immediately disables separation, cancels active transfers, and deletes the local model. */
    fun deleteModel()

    /** Releases internal coroutines and subscriptions held by this controller. */
    fun close() {}
}
