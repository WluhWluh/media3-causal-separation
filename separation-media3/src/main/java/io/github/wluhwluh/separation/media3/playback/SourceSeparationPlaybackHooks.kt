package io.github.wluhwluh.separation.media3.playback

import android.content.Context
import androidx.annotation.OptIn
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.trackselection.TrackSelector
import io.github.wluhwluh.separation.media3.model.SeparationPlaybackEvent
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged

/**
 * Playback-layer integration contract between the host's Media3 `ExoPlayer` / `RenderersFactory`
 * and the real-time source separation coordinator.
 */
@OptIn(UnstableApi::class)
interface SourceSeparationPlaybackHooks {
    /**
     * `true` while separation is active, loading, prefilling, in `BYPASS_UNSUPPORTED`, or inside
     * the `15 s` `GRACE_UNITY` window, instructing the player service to disable hardware offload.
     */
    val isAudioOffloadBlocked: StateFlow<Boolean>

    /** Transient one-shot user-facing events to be formatted and surfaced on the host main thread. */
    val playbackEvents: SharedFlow<SeparationPlaybackEvent>

    /** Creates the built-in [TrackSelector] used to snoop encoded audio metadata and coordinate paused refills. */
    fun createTrackSelector(context: Context): TrackSelector

    /**
     * Registers a custom host [SeparationTrackBridge] (such as a custom `DefaultTrackSelector`
     * subclass using [SeparationTrackSelectorHelper]) instead of [createTrackSelector].
     */
    fun attachTrackBridge(bridge: SeparationTrackBridge?) {}

    /** Wraps the underlying `DefaultAudioSink` with the separation decorator. */
    fun wrapAudioSink(delegate: AudioSink): AudioSink

    /**
     * Attaches the active [Player] on the application thread to observe pause/seekable state safely
     * (and register automatic output-route monitoring when enabled).
     */
    fun attachPlayer(player: Player)

    /** Notifies separation of USB DAC Bit-Perfect exclusivity changes. */
    fun onBitPerfectStateChanged(active: Boolean)

    /**
     * Explicitly notifies separation that the active audio output route changed (e.g. speaker,
     * wired headset, Bluetooth), in addition to optional built-in `AudioDeviceCallback` monitoring.
     */
    fun onAudioRouteChanged() {}

    /** Cancels timers, detaches listeners/callbacks, and synchronously releases native session handles. */
    fun release()
}

/**
 * Combines the user's audio-offload preference with separation's offload-block signal and
 * suppresses duplicate emissions caused by unrelated sound-setting updates (volume, balance, tempo).
 */
fun effectiveAudioOffloadFlow(
    userAudioOffload: Flow<Boolean>,
    separationOffloadBlocked: Flow<Boolean>,
): Flow<Boolean> {
    return combine(
        userAudioOffload,
        separationOffloadBlocked,
    ) { offloadEnabled, blocked ->
        offloadEnabled && !blocked
    }.distinctUntilChanged()
}
