package io.github.wluhwluh.separation.media3.playback

import android.content.Context
import androidx.annotation.OptIn
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.trackselection.TrackSelector
import io.github.wluhwluh.separation.media3.model.SeparationExternalBlockReason
import io.github.wluhwluh.separation.media3.model.SeparationPlaybackEvent
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged

/**
 * Independent playback binding handle representing one `ExoPlayer` / `AudioSink` instance
 * participating in a [SourceSeparationPlaybackHooks] coordinator.
 *
 * Single-player apps create one binding; dual-deck crossfade engines (e.g. Deck A / Deck B swaps)
 * and dynamic multi-player lifecycles create one binding per player. All bindings share a single
 * native inference session, model weight allocation, and worker thread pool via isolated
 * dynamically grown recurrent-cache slots.
 */
@OptIn(UnstableApi::class)
interface SeparationPlaybackBinding : AutoCloseable {
    /** Stable unique identifier for this binding within its coordinator. */
    val bindingId: Long

    /** Creates a [TrackSelector] bound exclusively to this player's separation sink. */
    fun createTrackSelector(context: Context): TrackSelector

    /** Registers a custom [SeparationTrackBridge] for this binding instead of [createTrackSelector]. */
    fun attachTrackBridge(bridge: SeparationTrackBridge?)

    /** Wraps this player's underlying `DefaultAudioSink` with the separation decorator. */
    fun wrapAudioSink(delegate: AudioSink): AudioSink

    /** Attaches the [Player] owning this binding to observe pause/seekable refill eligibility. */
    fun attachPlayer(player: Player)

    /**
     * Arms a one-shot hidden pre-roll for a manual seek to [targetPositionMs] and returns the raw
     * player position in milliseconds that the host must pass to ExoPlayer, or `null` when the
     * host should issue an ordinary seek.
     *
     * Why the raw position is returned to the host: UI/MediaSession must keep showing the logical
     * target while the main decoder is asked to decode the preceding pre-roll lead of real PCM. The
     * sink consumes that lead as model pre-roll and discards it before playback output, so the
     * host only needs to seek low and mask the logical position/events until the sink catches up.
     */
    fun prepareHiddenSeekPreroll(targetPositionMs: Long, trackKey: String? = null): Long? = null

    /** Cancels an armed hidden pre-roll that has not reached the audio sink yet. */
    fun cancelHiddenSeekPreroll() {}

    /** Whether the host should keep masking the raw player position until target output starts. */
    fun isHiddenSeekPrerollDisplayActive(): Boolean = false

    /**
     * Marks this binding as the coordinator's primary (foreground) binding for UI state, session
     * phase, unsupported-track notices, and primary overload handling.
     */
    fun markAsPrimary()

    /**
     * Detaches listeners, releases this binding's leased cache slots, and removes it from the
     * coordinator without tearing down other active bindings or the shared native session.
     *
     * Idempotent and also triggered automatically when the wrapped [AudioSink.release] runs.
     */
    override fun close()
}

/**
 * Playback-layer integration contract between the host's Media3 `ExoPlayer` / `RenderersFactory`
 * instance(s) and the real-time source separation coordinator.
 */
@OptIn(UnstableApi::class)
interface SourceSeparationPlaybackHooks {
    /**
     * `true` while separation is active, loading, prefilling, in `BYPASS_UNSUPPORTED`, or inside
     * the `15 s` `GRACE_UNITY` window on any bound player, instructing the host to disable
     * hardware audio offload.
     */
    val isAudioOffloadBlocked: StateFlow<Boolean>

    /** Transient one-shot user-facing events to be formatted and surfaced on the host main thread. */
    val playbackEvents: SharedFlow<SeparationPlaybackEvent>

    /**
     * Creates a [SeparationPlaybackBinding] for one `ExoPlayer` instance sharing this coordinator's
     * underlying native inference session and worker thread pool.
     *
     * The first binding created while no primary exists automatically becomes primary. Multi-deck
     * hosts should call [SeparationPlaybackBinding.markAsPrimary] whenever the foreground deck
     * swaps and [SeparationPlaybackBinding.close] when a player is released or rebuilt.
     */
    fun createBinding(isPrimary: Boolean = false): SeparationPlaybackBinding

    /**
     * Notifies separation of an external route or host policy exclusivity change (e.g. USB DAC
     * Bit-Perfect, remote Cast playback, or battery-saver offload enforcement).
     */
    fun setExternalBlock(
        reason: SeparationExternalBlockReason,
        active: Boolean,
    )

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
