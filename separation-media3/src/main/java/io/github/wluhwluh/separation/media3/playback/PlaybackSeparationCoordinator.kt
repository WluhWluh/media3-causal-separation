package io.github.wluhwluh.separation.media3.playback

import android.content.Context
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.os.Process
import androidx.annotation.OptIn
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.trackselection.TrackSelector
import io.github.wluhwluh.separation.core.model.EngineFormatFailureReason
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.model.SeparationPlaybackEvent
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SeparationUnsupportedReason
import io.github.wluhwluh.separation.media3.model.UnsupportedNoticeTrigger
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Pure-Kotlin state tracker for `AudioManager.AudioDeviceCallback` output-device changes.
 *
 * Why this exists: Android fires an initial `onAudioDevicesAdded(...)` snapshot right after
 * `registerAudioDeviceCallback`, and also notifies about input/microphone devices. Tracking the
 * connected output-device ID set ensures only genuine post-registration playback route changes trigger
 * latency recalibration.
 */
internal class OutputDeviceSetTracker(
    initialOutputDeviceIds: Set<Int>,
) {
    private var lastKnownOutputIds: Set<Int> = initialOutputDeviceIds.toSet()

    fun onDevicesChanged(
        hasAnyOutputDelta: Boolean,
        currentOutputDeviceIds: Set<Int>,
    ): Boolean {
        if (!hasAnyOutputDelta) return false
        if (currentOutputDeviceIds == lastKnownOutputIds) return false
        lastKnownOutputIds = currentOutputDeviceIds.toSet()
        return true
    }
}

internal interface AudioDeviceRouteMonitor {
    fun start(onRouteChanged: () -> Unit)
    fun stop()
}

private class AndroidAudioDeviceRouteMonitor(
    context: Context,
) : AudioDeviceRouteMonitor {

    private val audioManager = context.applicationContext
        .getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    private var registeredCallback: AudioDeviceCallback? = null

    override fun start(onRouteChanged: () -> Unit) {
        val am = audioManager ?: return
        stop()
        val initialIds = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).map { it.id }.toSet()
        val tracker = OutputDeviceSetTracker(initialIds)
        val callback = object : AudioDeviceCallback() {
            override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) {
                val hasSink = addedDevices.any { it.isSink }
                val nowIds = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).map { it.id }.toSet()
                if (tracker.onDevicesChanged(hasSink, nowIds)) {
                    onRouteChanged()
                }
            }

            override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) {
                val hasSink = removedDevices.any { it.isSink }
                val nowIds = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).map { it.id }.toSet()
                if (tracker.onDevicesChanged(hasSink, nowIds)) {
                    onRouteChanged()
                }
            }
        }
        am.registerAudioDeviceCallback(callback, Handler(Looper.getMainLooper()))
        registeredCallback = callback
    }

    override fun stop() {
        val cb = registeredCallback ?: return
        registeredCallback = null
        runCatching { audioManager?.unregisterAudioDeviceCallback(cb) }
    }
}

/**
 * Immutable playback-layer snapshot of real-time source separation state.
 */
data class PlaybackSeparationSnapshot(
    val userEnabled: Boolean = false,
    val isPlaying: Boolean = false,
    val sessionPhase: SeparationSessionPhase = SeparationSessionPhase.IDLE,
    val unsupportedReason: SeparationUnsupportedReason? = null,
    val performanceLoadPercent: Int? = null,
    val savedBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND,
    val liveBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND,
    val bitPerfectBlocked: Boolean = false,
    val isAudioOffloadBlocked: Boolean = false,
)

/**
 * Playback coordinator bridging Media3 `ExoPlayer` / `RenderersFactory`, [SeparationTrackSelector]
 * (or custom [SeparationTrackBridge]), [SeparationWorkerExecutor], and [SourceSeparationAudioSink].
 *
 * Designed to be re-entrant across multiple service create/destroy cycles within the same
 * application process: each [wrapAudioSink] creates a fresh worker/sink binding and safely tears
 * down any superseded binding.
 */
@OptIn(UnstableApi::class)
class PlaybackSeparationCoordinator internal constructor(
    private val runtimeProvider: SourceSeparationRuntimeProvider,
    private val modelRepository: SourceSeparationModelRepository,
    private val passthroughProbe: PassthroughFallbackProbe,
    private val graceTimerSchedulerFactory: () -> GraceTimerScheduler,
    private val audioDeviceRouteMonitorFactory: () -> AudioDeviceRouteMonitor?,
    private val numCpuThreads: Int?,
    private val autoMonitorAudioRouteChanges: Boolean,
    private val clockMs: () -> Long,
    private val nanoTimeProvider: () -> Long,
    private val threadPrioritySetter: () -> Unit,
    private val graceReleaseDelayMs: Long,
    private val prefillMaxMs: Long,
    private val absorbLeadWaitMaxMs: Long,
    private val eosHardTimeoutMs: Long,
    private val pausedRefillTargetUs: Long,
) : SourceSeparationPlaybackHooks {

    @JvmOverloads
    constructor(
        context: Context,
        runtimeProvider: SourceSeparationRuntimeProvider,
        modelRepository: SourceSeparationModelRepository,
        passthroughProbe: PassthroughFallbackProbe = DefaultPassthroughFallbackProbe(),
        numCpuThreads: Int? = null,
        autoMonitorAudioRouteChanges: Boolean = true,
    ) : this(
        runtimeProvider = runtimeProvider,
        modelRepository = modelRepository,
        passthroughProbe = passthroughProbe,
        graceTimerSchedulerFactory = { DefaultGraceTimerScheduler() },
        audioDeviceRouteMonitorFactory = {
            if (autoMonitorAudioRouteChanges) {
                AndroidAudioDeviceRouteMonitor(context.applicationContext)
            } else {
                null
            }
        },
        numCpuThreads = numCpuThreads,
        autoMonitorAudioRouteChanges = autoMonitorAudioRouteChanges,
        clockMs = { System.nanoTime() / 1_000_000L },
        nanoTimeProvider = System::nanoTime,
        threadPrioritySetter = {
            try {
                Process.setThreadPriority(SeparationWorkerExecutor.WORKER_THREAD_PRIORITY)
            } catch (_: Throwable) {
            }
        },
        graceReleaseDelayMs = SeparationWorkerExecutor.DEFAULT_GRACE_RELEASE_DELAY_MS,
        prefillMaxMs = SourceSeparationAudioSink.DEFAULT_PREFILL_MAX_MS,
        absorbLeadWaitMaxMs = SourceSeparationAudioSink.DEFAULT_ABSORB_LEAD_WAIT_MAX_MS,
        eosHardTimeoutMs = SourceSeparationAudioSink.DEFAULT_EOS_HARD_TIMEOUT_MS,
        pausedRefillTargetUs = SourceSeparationAudioSink.DEFAULT_PAUSED_REFILL_TARGET_US,
    )

    private class ActiveSinkBinding(
        val id: Long,
        val workerExecutor: SeparationWorkerExecutor,
        val audioSink: SourceSeparationAudioSink,
    )

    private val stateLock = Any()
    // Dedicated lock serializing AudioDeviceRouteMonitor start()/stop() without nesting under stateLock.
    private val routeMonitorLock = Any()
    private val pausedRefillEligible = AtomicBoolean(false)

    @Volatile
    private var currentTrackBridge: SeparationTrackBridge? = null

    private val dynamicTrackBridge = object : SeparationTrackBridge {
        override fun findSnoopedAudioFormat(periodUid: Any?): SnoopedAudioFormat? {
            return currentTrackBridge?.findSnoopedAudioFormat(periodUid)
        }

        override fun triggerPausedZeroOffsetRefill(listener: AudioSink.Listener?) {
            currentTrackBridge?.triggerPausedZeroOffsetRefill(listener)
        }
    }

    // Mutable playback state below is guarded by [stateLock] (activeRouteMonitor is guarded by [routeMonitorLock]).
    private var bindingSequence: Long = 0L
    private var activeBinding: ActiveSinkBinding? = null
    private var attachedPlayer: Player? = null
    private var attachedPlayerListener: Player.Listener? = null
    private var activeRouteMonitor: AudioDeviceRouteMonitor? = null

    private var userEnabled: Boolean = false
    private var latestIsPlaying: Boolean = false
    private var latestPhase: SeparationSessionPhase = SeparationSessionPhase.IDLE
    private var latestUnsupportedReason: SeparationUnsupportedReason? = null
    private var cachedPerformanceLoadPercent: Int? = null
    private var publishedPerformanceLoadPercent: Int? = null
    private var lastPerformanceLoadPublishMs: Long = Long.MIN_VALUE
    private var savedBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND
    private var liveBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND
    private var bitPerfectBlocked: Boolean = false
    private var latestOffloadBlocked: Boolean = false
    private var faultEmittedForCurrentActivation: Boolean = false

    private val _snapshot = MutableStateFlow(PlaybackSeparationSnapshot())
    val snapshot: StateFlow<PlaybackSeparationSnapshot> = _snapshot.asStateFlow()

    private val _isAudioOffloadBlocked = MutableStateFlow(false)
    override val isAudioOffloadBlocked: StateFlow<Boolean> = _isAudioOffloadBlocked.asStateFlow()

    private val _playbackEvents = MutableSharedFlow<SeparationPlaybackEvent>(
        replay = 0,
        extraBufferCapacity = 16,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    override val playbackEvents: SharedFlow<SeparationPlaybackEvent> = _playbackEvents.asSharedFlow()

    // -------------------------------------------------------------------------
    // SourceSeparationPlaybackHooks (ExoPlayer & RenderersFactory entry points)
    // -------------------------------------------------------------------------

    override fun createTrackSelector(context: Context): TrackSelector {
        val selector = SeparationTrackSelector(context)
        currentTrackBridge = selector
        return selector
    }

    override fun attachTrackBridge(bridge: SeparationTrackBridge?) {
        currentTrackBridge = bridge
    }

    override fun wrapAudioSink(delegate: AudioSink): AudioSink {
        val wetRing = WetStemRingBuffer()
        val overloadTracker = SeparationOverloadTracker()
        val calibrator = DownstreamLatencyCalibrator()
        val graceScheduler = graceTimerSchedulerFactory()

        val bindingId = synchronized(stateLock) { ++bindingSequence }
        var sinkRef: SourceSeparationAudioSink? = null

        val workerExecutor = SeparationWorkerExecutor(
            runtimeProvider = runtimeProvider,
            modelRepository = modelRepository,
            wetStemRingBuffer = wetRing,
            overloadTracker = overloadTracker,
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() {
                    sinkRef?.onWorkerSessionReady()
                }

                override fun onSessionInitFailed(
                    reason: SessionCreationFailureReason,
                    detail: String?,
                ) {
                    handleFaultDisable(
                        bindingId = bindingId,
                        event = SeparationPlaybackEvent.SessionInitFailed(reason = reason, detail = detail),
                        alreadyStoppedInSink = false,
                    )
                }

                override fun onFormatRejected(
                    generation: Long,
                    reason: EngineFormatFailureReason,
                ) {
                    sinkRef?.onWorkerFormatRejected(generation, reason)
                }

                override fun onEosDrained(generation: Long, wetReadyCursor: Long) {
                    sinkRef?.onWorkerEosDrained(generation)
                }

                override fun onPerformanceLoadUpdated(loadPercent: Int?) {
                    handlePerformanceLoadUpdated(bindingId = bindingId, loadPercent = loadPercent)
                }

                override fun onOverloadDetected(
                    consecutiveCount: Int,
                    lastElapsedMs: Double,
                    effectiveBudgetMs: Double,
                ) {
                    handleFaultDisable(
                        bindingId = bindingId,
                        event = SeparationPlaybackEvent.OverloadAutoDisabled(
                            consecutiveOverloadBlocks = consecutiveCount,
                            lastElapsedMs = lastElapsedMs,
                            effectiveBudgetMs = effectiveBudgetMs,
                        ),
                        alreadyStoppedInSink = false,
                    )
                }

                override fun onRuntimeFault(detail: String?) {
                    handleFaultDisable(
                        bindingId = bindingId,
                        event = SeparationPlaybackEvent.RuntimeFaultDisabled(detail = detail),
                        alreadyStoppedInSink = false,
                    )
                }
            },
            graceTimerScheduler = graceScheduler,
            ownsGraceTimerScheduler = true,
            numCpuThreads = numCpuThreads,
            nanoTimeProvider = nanoTimeProvider,
            threadPrioritySetter = threadPrioritySetter,
        )

        val sink = SourceSeparationAudioSink(
            inner = delegate,
            trackBridge = dynamicTrackBridge,
            passthroughProbe = passthroughProbe,
            workerExecutor = workerExecutor,
            wetStemRingBuffer = wetRing,
            overloadTracker = overloadTracker,
            calibrator = calibrator,
            callbacks = object : SeparationSinkCallbacks {
                override fun onSessionPhaseChanged(
                    phase: SeparationSessionPhase,
                    isAudioOffloadBlocked: Boolean,
                ) {
                    synchronized(stateLock) {
                        if (activeBinding?.id != bindingId) return
                        latestPhase = phase
                        latestOffloadBlocked = isAudioOffloadBlocked
                        latestUnsupportedReason = if (phase == SeparationSessionPhase.BYPASS_UNSUPPORTED) {
                            sinkRef?.currentUnsupportedReason ?: latestUnsupportedReason
                        } else {
                            null
                        }
                        syncPerformanceLoadForPhaseLocked(phase)
                        publishStateLocked()
                    }
                }

                override fun onPlaybackActiveChanged(isPlaying: Boolean) {
                    synchronized(stateLock) {
                        if (activeBinding?.id != bindingId || latestIsPlaying == isPlaying) return
                        latestIsPlaying = isPlaying
                        if (!isPlaying) {
                            clearPerformanceLoadLocked(clearCached = false)
                        } else if (latestPhase == SeparationSessionPhase.RUNNING_WET) {
                            val cached = cachedPerformanceLoadPercent
                            if (publishedPerformanceLoadPercent == null && cached != null) {
                                publishedPerformanceLoadPercent = cached
                                lastPerformanceLoadPublishMs = Long.MIN_VALUE
                            }
                        }
                        publishStateLocked()
                    }
                }

                override fun onUnsupportedTrackBypassed(
                    reason: SeparationUnsupportedReason,
                    trigger: UnsupportedNoticeTrigger,
                ) {
                    val isCurrent = synchronized(stateLock) {
                        if (activeBinding?.id != bindingId) {
                            false
                        } else {
                            latestUnsupportedReason = reason
                            publishStateLocked()
                            true
                        }
                    }
                    if (isCurrent) {
                        _playbackEvents.tryEmit(
                            SeparationPlaybackEvent.UnsupportedTrackBypassed(
                                reason = reason,
                                trigger = trigger,
                            ),
                        )
                    }
                }

                override fun onOverloadDetected(
                    consecutiveCount: Int,
                    lastElapsedMs: Double,
                    effectiveBudgetMs: Double,
                ) {
                    handleFaultDisable(
                        bindingId = bindingId,
                        event = SeparationPlaybackEvent.OverloadAutoDisabled(
                            consecutiveOverloadBlocks = consecutiveCount,
                            lastElapsedMs = lastElapsedMs,
                            effectiveBudgetMs = effectiveBudgetMs,
                        ),
                        alreadyStoppedInSink = true,
                    )
                }
            },
            isPausedRefillEligible = pausedRefillEligible::get,
            clockMs = clockMs,
            prefillMaxMs = prefillMaxMs,
            absorbLeadWaitMaxMs = absorbLeadWaitMaxMs,
            eosHardTimeoutMs = eosHardTimeoutMs,
            pausedRefillTargetUs = pausedRefillTargetUs,
            graceReleaseDelayMs = graceReleaseDelayMs,
        )
        sinkRef = sink

        val newBinding = ActiveSinkBinding(
            id = bindingId,
            workerExecutor = workerExecutor,
            audioSink = sink,
        )

        var previousBinding: ActiveSinkBinding?
        var shouldActivateImmediately = false
        var initialBlend = SourceSeparationMixCurve.DEFAULT_BLEND
        synchronized(stateLock) {
            previousBinding = activeBinding
            activeBinding = newBinding
            latestIsPlaying = false
            latestPhase = SeparationSessionPhase.IDLE
            latestUnsupportedReason = null
            latestOffloadBlocked = false
            clearPerformanceLoadLocked(clearCached = true)
            shouldActivateImmediately = userEnabled && !bitPerfectBlocked
            initialBlend = liveBlend
            publishStateLocked()
        }

        previousBinding?.workerExecutor?.shutdownBlocking()
        if (shouldActivateImmediately) {
            sink.setSeparationEnabled(enabled = true, blend = initialBlend)
        }
        return sink
    }

    override fun attachPlayer(player: Player) {
        val listener = object : Player.Listener {
            override fun onEvents(player: Player, events: Player.Events) {
                updatePausedRefillEligibility(
                    playbackState = player.playbackState,
                    playWhenReady = player.playWhenReady,
                    isCurrentMediaItemSeekable = player.isCurrentMediaItemSeekable,
                )
            }
        }

        var prevPlayer: Player?
        var prevListener: Player.Listener?

        synchronized(stateLock) {
            prevPlayer = attachedPlayer
            prevListener = attachedPlayerListener
            attachedPlayer = player
            attachedPlayerListener = listener
        }

        if (prevPlayer != null && prevListener != null) {
            runCatching { prevPlayer.removeListener(prevListener) }
        }

        // Why routeMonitorLock: serializes stop()/start() so a concurrent release() can never run
        // stop() before start() and leave an orphan AudioDeviceCallback registered.
        synchronized(routeMonitorLock) {
            activeRouteMonitor?.stop()
            activeRouteMonitor = null
            val stillAttached = synchronized(stateLock) { attachedPlayer === player }
            if (stillAttached && autoMonitorAudioRouteChanges) {
                val monitor = audioDeviceRouteMonitorFactory()
                if (monitor != null) {
                    monitor.start { onAudioRouteChanged() }
                    activeRouteMonitor = monitor
                }
            }
        }

        updatePausedRefillEligibility(
            playbackState = player.playbackState,
            playWhenReady = player.playWhenReady,
            isCurrentMediaItemSeekable = player.isCurrentMediaItemSeekable,
        )
        player.addListener(listener)
    }

    override fun onBitPerfectStateChanged(active: Boolean) {
        var sinkToDisable: SourceSeparationAudioSink? = null
        var emitConflictEvent = false

        synchronized(stateLock) {
            bitPerfectBlocked = active
            if (active) {
                val wasUserEnabled = userEnabled
                val needsStop = userEnabled ||
                    latestOffloadBlocked ||
                    latestPhase != SeparationSessionPhase.IDLE
                userEnabled = false
                faultEmittedForCurrentActivation = false
                if (needsStop) {
                    sinkToDisable = activeBinding?.audioSink
                    if (sinkToDisable == null) {
                        latestPhase = SeparationSessionPhase.IDLE
                        latestUnsupportedReason = null
                        latestOffloadBlocked = false
                        clearPerformanceLoadLocked(clearCached = true)
                    }
                }
                emitConflictEvent = wasUserEnabled
            }
            publishStateLocked()
        }

        sinkToDisable?.forceDisableImmediately()
        if (emitConflictEvent) {
            _playbackEvents.tryEmit(SeparationPlaybackEvent.BitPerfectConflictDisabled)
        }
    }

    override fun onAudioRouteChanged() {
        val sink = synchronized(stateLock) { activeBinding?.audioSink }
        sink?.notifyAudioRouteChanged()
    }

    override fun release() {
        var bindingToClose: ActiveSinkBinding?
        var playerToDetach: Player?
        var listenerToDetach: Player.Listener?

        synchronized(stateLock) {
            bindingToClose = activeBinding
            playerToDetach = attachedPlayer
            listenerToDetach = attachedPlayerListener
            activeBinding = null
            attachedPlayer = null
            attachedPlayerListener = null
            currentTrackBridge = null
            pausedRefillEligible.set(false)
            userEnabled = false
            faultEmittedForCurrentActivation = false
            latestIsPlaying = false
            latestPhase = SeparationSessionPhase.IDLE
            latestUnsupportedReason = null
            latestOffloadBlocked = false
            clearPerformanceLoadLocked(clearCached = true)
            publishStateLocked()
        }

        synchronized(routeMonitorLock) {
            activeRouteMonitor?.stop()
            activeRouteMonitor = null
        }
        if (playerToDetach != null && listenerToDetach != null) {
            runCatching { playerToDetach.removeListener(listenerToDetach) }
        }
        bindingToClose?.workerExecutor?.shutdownBlocking()
    }

    // -------------------------------------------------------------------------
    // Public Control API (consumed by on-device tests and UI controller layer)
    // -------------------------------------------------------------------------

    /**
     * Hydrates the persisted blend preference without emitting an unsupported-track notice.
     */
    fun restoreSavedBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        var sinkToUpdate: SourceSeparationAudioSink? = null
        synchronized(stateLock) {
            savedBlend = sanitized
            liveBlend = sanitized
            if (userEnabled) {
                sinkToUpdate = activeBinding?.audioSink
            }
            publishStateLocked()
        }
        sinkToUpdate?.setUserBlend(sanitized, isCommit = false)
    }

    /**
     * Enables or manually disables separation.
     * Enabling automatically restores [PlaybackSeparationSnapshot.savedBlend]; manual disabling
     * updates [PlaybackSeparationSnapshot.userEnabled] to `false` immediately while letting the
     * sink stay hot in `GRACE_UNITY` for `15 s`.
     */
    fun setEnabled(enabled: Boolean) {
        if (enabled) {
            var sinkToEnable: SourceSeparationAudioSink? = null
            var targetBlend = SourceSeparationMixCurve.DEFAULT_BLEND
            var blockedByBitPerfect = false

            synchronized(stateLock) {
                if (bitPerfectBlocked) {
                    userEnabled = false
                    blockedByBitPerfect = true
                } else {
                    userEnabled = true
                    liveBlend = savedBlend
                    targetBlend = savedBlend
                    faultEmittedForCurrentActivation = false
                    sinkToEnable = activeBinding?.audioSink
                }
                publishStateLocked()
            }

            if (blockedByBitPerfect) {
                _playbackEvents.tryEmit(SeparationPlaybackEvent.BitPerfectConflictDisabled)
                return
            }
            sinkToEnable?.setSeparationEnabled(enabled = true, blend = targetBlend)
        } else {
            var sinkToDisable: SourceSeparationAudioSink?
            var targetBlend: Float

            synchronized(stateLock) {
                userEnabled = false
                faultEmittedForCurrentActivation = false
                sinkToDisable = activeBinding?.audioSink
                targetBlend = savedBlend
                if (sinkToDisable == null) {
                    latestPhase = SeparationSessionPhase.IDLE
                    latestUnsupportedReason = null
                    latestOffloadBlocked = false
                    clearPerformanceLoadLocked(clearCached = true)
                }
                publishStateLocked()
            }

            sinkToDisable?.setSeparationEnabled(enabled = false, blend = targetBlend)
        }
    }

    /** Applies a live slider drag preview without persisting [blend] or emitting unsupported notices. */
    fun previewBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        val sink = synchronized(stateLock) {
            liveBlend = sanitized
            publishStateLocked()
            activeBinding?.audioSink
        }
        sink?.setUserBlend(sanitized, isCommit = false)
    }

    /**
     * Commits a final slider position to [PlaybackSeparationSnapshot.savedBlend]. If separation is
     * currently enabled on an unsupported track, emits an unsupported-track notice once.
     */
    fun commitBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        var sink: SourceSeparationAudioSink?
        var unsupportedToEmit: SeparationUnsupportedReason? = null

        synchronized(stateLock) {
            savedBlend = sanitized
            liveBlend = sanitized
            sink = activeBinding?.audioSink
            if (userEnabled && latestPhase == SeparationSessionPhase.BYPASS_UNSUPPORTED) {
                unsupportedToEmit =
                    latestUnsupportedReason ?: SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED
            }
            publishStateLocked()
        }

        sink?.setUserBlend(sanitized, isCommit = true)
        unsupportedToEmit?.let { reason ->
            _playbackEvents.tryEmit(
                SeparationPlaybackEvent.UnsupportedTrackBypassed(
                    reason = reason,
                    trigger = UnsupportedNoticeTrigger.BLEND_COMMITTED_WHILE_UNSUPPORTED,
                ),
            )
        }
    }

    /** Resets the mix slider to center (`0.5f`, unity balance). */
    fun resetBlend() {
        commitBlend(SourceSeparationMixCurve.DEFAULT_BLEND)
    }

    /** Immediately disables separation, skipping the `15 s` grace period and releasing the session. */
    fun forceDisableNow() {
        val sink = synchronized(stateLock) {
            userEnabled = false
            faultEmittedForCurrentActivation = false
            val current = activeBinding?.audioSink
            if (current == null) {
                latestPhase = SeparationSessionPhase.IDLE
                latestUnsupportedReason = null
                latestOffloadBlocked = false
                clearPerformanceLoadLocked(clearCached = true)
            }
            publishStateLocked()
            current
        }
        sink?.forceDisableImmediately()
    }

    fun diagnosticTelemetry(): String = synchronized(stateLock) {
        activeBinding?.audioSink?.diagnosticTelemetry() ?: "unbound"
    }

    // -------------------------------------------------------------------------
    // Internal Helpers & Test Seams
    // -------------------------------------------------------------------------

    internal fun attachTrackBridgeForTesting(bridge: SeparationTrackBridge?) {
        currentTrackBridge = bridge
    }

    internal fun updatePausedRefillEligibility(
        playbackState: Int,
        playWhenReady: Boolean,
        isCurrentMediaItemSeekable: Boolean,
    ) {
        pausedRefillEligible.set(
            playbackState == Player.STATE_READY &&
                !playWhenReady &&
                isCurrentMediaItemSeekable,
        )
    }

    internal fun isPausedRefillEligibleSnapshot(): Boolean = pausedRefillEligible.get()

    private fun handleFaultDisable(
        bindingId: Long,
        event: SeparationPlaybackEvent,
        alreadyStoppedInSink: Boolean,
    ) {
        var sinkToStop: SourceSeparationAudioSink? = null
        var shouldEmitEvent = false

        synchronized(stateLock) {
            if (activeBinding?.id != bindingId) return
            if (faultEmittedForCurrentActivation) return
            val wasActive = userEnabled || latestOffloadBlocked
            faultEmittedForCurrentActivation = true
            userEnabled = false
            if (!alreadyStoppedInSink) {
                sinkToStop = activeBinding?.audioSink
            }
            shouldEmitEvent = wasActive
            clearPerformanceLoadLocked(clearCached = true)
            publishStateLocked()
        }

        sinkToStop?.forceDisableImmediately()
        if (shouldEmitEvent) {
            _playbackEvents.tryEmit(event)
        }
    }

    private fun handlePerformanceLoadUpdated(bindingId: Long, loadPercent: Int?) {
        synchronized(stateLock) {
            if (activeBinding?.id != bindingId) return
            if (loadPercent == null) {
                val changed = publishedPerformanceLoadPercent != null
                clearPerformanceLoadLocked(clearCached = true)
                if (changed) {
                    publishStateLocked()
                }
                return
            }

            when (latestPhase) {
                SeparationSessionPhase.PREFILLING -> {
                    cachedPerformanceLoadPercent = loadPercent
                }

                SeparationSessionPhase.RUNNING_WET -> {
                    cachedPerformanceLoadPercent = loadPercent
                    if (!latestIsPlaying) return
                    val nowMs = clockMs()
                    val firstReading = publishedPerformanceLoadPercent == null
                    val intervalElapsed = lastPerformanceLoadPublishMs == Long.MIN_VALUE ||
                        (nowMs - lastPerformanceLoadPublishMs) >= DEFAULT_PERFORMANCE_LOAD_PUBLISH_INTERVAL_MS
                    if (firstReading || (loadPercent != publishedPerformanceLoadPercent && intervalElapsed)) {
                        publishedPerformanceLoadPercent = loadPercent
                        lastPerformanceLoadPublishMs = nowMs
                        publishStateLocked()
                    }
                }

                else -> Unit
            }
        }
    }

    private fun syncPerformanceLoadForPhaseLocked(phase: SeparationSessionPhase) {
        when (phase) {
            SeparationSessionPhase.RUNNING_WET -> {
                if (!latestIsPlaying) {
                    clearPerformanceLoadLocked(clearCached = false)
                } else {
                    val cached = cachedPerformanceLoadPercent
                    if (publishedPerformanceLoadPercent == null && cached != null) {
                        publishedPerformanceLoadPercent = cached
                        lastPerformanceLoadPublishMs = clockMs()
                    }
                }
            }

            SeparationSessionPhase.PREFILLING -> {
                publishedPerformanceLoadPercent = null
                lastPerformanceLoadPublishMs = Long.MIN_VALUE
            }

            SeparationSessionPhase.IDLE,
            SeparationSessionPhase.LOADING_MODEL,
            SeparationSessionPhase.GRACE_UNITY,
            SeparationSessionPhase.BYPASS_UNSUPPORTED,
            SeparationSessionPhase.DEGRADED,
            -> clearPerformanceLoadLocked(clearCached = true)
        }
    }

    private fun clearPerformanceLoadLocked(clearCached: Boolean) {
        if (clearCached) {
            cachedPerformanceLoadPercent = null
        }
        publishedPerformanceLoadPercent = null
        lastPerformanceLoadPublishMs = Long.MIN_VALUE
    }

    private fun publishStateLocked() {
        val current = PlaybackSeparationSnapshot(
            userEnabled = userEnabled,
            isPlaying = latestIsPlaying,
            sessionPhase = latestPhase,
            unsupportedReason = latestUnsupportedReason,
            performanceLoadPercent = publishedPerformanceLoadPercent,
            savedBlend = savedBlend,
            liveBlend = liveBlend,
            bitPerfectBlocked = bitPerfectBlocked,
            isAudioOffloadBlocked = latestOffloadBlocked,
        )
        _snapshot.value = current
        _isAudioOffloadBlocked.value = latestOffloadBlocked
    }

    companion object {
        const val DEFAULT_PERFORMANCE_LOAD_PUBLISH_INTERVAL_MS: Long = 350L
    }
}
