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
import io.github.wluhwluh.separation.core.diagnostics.SeparationDiagnostics
import io.github.wluhwluh.separation.core.model.EngineFormatFailureReason
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.model.SeparationExternalBlockReason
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
    val isAudioOffloadBlocked: Boolean = false,
    val externalBlockReasons: Set<SeparationExternalBlockReason> = emptySet(),
) {
    /** Whether any external route or host policy currently blocks separation. */
    val isExternallyBlocked: Boolean
        get() = externalBlockReasons.isNotEmpty()
}

/**
 * Unified playback coordinator bridging one or more Media3 `ExoPlayer` / `RenderersFactory`
 * instances, per-binding [SeparationTrackSelector] (or custom [SeparationTrackBridge]),
 * [SeparationWorkerPool], and [SourceSeparationAudioSink].
 *
 * Single-player hosts create one [SeparationPlaybackBinding]; dual-deck crossfade engines and
 * dynamic multi-player hosts create one binding per player. All bindings share one native inference
 * session, one model weight allocation, and one worker thread pool, growing recurrent-cache slots
 * on demand from 1 slot (`~0.9 MiB`) without clearing warm caches.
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
    private val postOverlapOverloadGraceMs: Long = DEFAULT_POST_OVERLAP_OVERLOAD_GRACE_MS,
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
                Process.setThreadPriority(SeparationWorkerPool.WORKER_THREAD_PRIORITY)
            } catch (_: Throwable) {
            }
        },
        graceReleaseDelayMs = SeparationWorkerPool.DEFAULT_GRACE_RELEASE_DELAY_MS,
        prefillMaxMs = SourceSeparationAudioSink.DEFAULT_PREFILL_MAX_MS,
        absorbLeadWaitMaxMs = SourceSeparationAudioSink.DEFAULT_ABSORB_LEAD_WAIT_MAX_MS,
        eosHardTimeoutMs = SourceSeparationAudioSink.DEFAULT_EOS_HARD_TIMEOUT_MS,
        pausedRefillTargetUs = SourceSeparationAudioSink.DEFAULT_PAUSED_REFILL_TARGET_US,
    )

    private class ManagedBinding(
        val id: Long,
    ) {
        val pausedRefillEligible = AtomicBoolean(false)
        val hiddenSeekPreroll = HiddenSeekPrerollController()

        @Volatile
        var trackBridge: SeparationTrackBridge? = null

        val dynamicTrackBridge: SeparationTrackBridge = object : SeparationTrackBridge {
            override fun findSnoopedAudioFormat(periodUid: Any?): SnoopedAudioFormat? =
                trackBridge?.findSnoopedAudioFormat(periodUid)

            override fun triggerPausedZeroOffsetRefill(listener: AudioSink.Listener?) {
                trackBridge?.triggerPausedZeroOffsetRefill(listener)
            }
        }

        // Guarded by [stateLock].
        var streamHandle: SeparationWorkerPool.StreamHandle? = null
        var audioSink: SourceSeparationAudioSink? = null
        var overloadTracker: SeparationOverloadTracker? = null
        var attachedPlayer: Player? = null
        var attachedPlayerListener: Player.Listener? = null
        var isPlaying: Boolean = false
        var phase: SeparationSessionPhase = SeparationSessionPhase.IDLE
        var unsupportedReason: SeparationUnsupportedReason? = null
        var unsupportedNoticeEmittedAsPrimary: Boolean = false
        var isOffloadBlocked: Boolean = false
        var cachedLoadPercent: Int? = null
        var degradedForOverlap: Boolean = false
        var closed: Boolean = false
    }

    private inner class BindingHandleImpl(
        private val managed: ManagedBinding,
    ) : SeparationPlaybackBinding {
        override val bindingId: Long
            get() = managed.id

        override fun createTrackSelector(context: Context): TrackSelector {
            val selector = SeparationTrackSelector(context)
            managed.trackBridge = selector
            return selector
        }

        override fun attachTrackBridge(bridge: SeparationTrackBridge?) {
            managed.trackBridge = bridge
        }

        override fun wrapAudioSink(delegate: AudioSink): AudioSink =
            wrapAudioSinkForBinding(managed = managed, delegate = delegate)

        override fun attachPlayer(player: Player) =
            attachPlayerForBinding(managed = managed, player = player)

        override fun prepareHiddenSeekPreroll(targetPositionMs: Long, trackKey: String?): Long? =
            prepareHiddenSeekPrerollForBinding(
                managed = managed,
                targetPositionMs = targetPositionMs,
                trackKey = trackKey,
            )

        override fun cancelHiddenSeekPreroll() = managed.hiddenSeekPreroll.cancel()

        override fun isHiddenSeekPrerollDisplayActive(): Boolean =
            managed.hiddenSeekPreroll.isDisplayActive()

        override fun markAsPrimary() = markBindingAsPrimary(managed.id)

        override fun close() = closeBinding(bindingId = managed.id, expectedSink = null)
    }

    private val stateLock = Any()

    // Dedicated lock serializing AudioDeviceRouteMonitor start()/stop() without nesting under stateLock.
    private val routeMonitorLock = Any()

    // Mutable playback state below is guarded by [stateLock] (activeRouteMonitor is guarded by [routeMonitorLock]).
    private var bindingSequence: Long = 0L
    private var workerPool: SeparationWorkerPool? = null
    private val bindings = LinkedHashMap<Long, ManagedBinding>()
    private var primaryBindingId: Long? = null
    private var activeRouteMonitor: AudioDeviceRouteMonitor? = null

    private var userEnabled: Boolean = false
    private var publishedPerformanceLoadPercent: Int? = null
    private var lastPerformanceLoadPublishMs: Long = Long.MIN_VALUE
    private var savedBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND
    private var liveBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND
    private val activeExternalBlocks = LinkedHashSet<SeparationExternalBlockReason>()
    private var faultEmittedForCurrentActivation: Boolean = false

    // Lock-free overlap-protection state updated only under [stateLock] in [updateOverlapStateLocked].
    // On overlap exit we write [overlapOverloadGraceUntilMs] before clearing
    // [isMultiDeckOverlapActive] (paired with reading [isMultiDeckOverlapActive] first below) so
    // audio and worker threads never observe an unprotected gap between the two phases.
    @Volatile
    private var isMultiDeckOverlapActive: Boolean = false

    @Volatile
    private var overlapOverloadGraceUntilMs: Long = Long.MIN_VALUE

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
    // SourceSeparationPlaybackHooks
    // -------------------------------------------------------------------------

    override fun createBinding(isPrimary: Boolean): SeparationPlaybackBinding {
        val managed = synchronized(stateLock) {
            val id = ++bindingSequence
            val binding = ManagedBinding(id = id)
            bindings[id] = binding
            if (isPrimary || primaryBindingId == null) {
                primaryBindingId = id
            }
            publishStateLocked()
            binding
        }
        return BindingHandleImpl(managed)
    }

    override fun setExternalBlock(
        reason: SeparationExternalBlockReason,
        active: Boolean,
    ) {
        var sinksToDisable: List<SourceSeparationAudioSink> = emptyList()
        var eventToEmit: SeparationPlaybackEvent? = null

        synchronized(stateLock) {
            if (active) {
                activeExternalBlocks.add(reason)
                val wasUserEnabled = userEnabled
                val needsStop = userEnabled ||
                    bindings.values.any { it.isOffloadBlocked || it.phase != SeparationSessionPhase.IDLE }
                userEnabled = false
                faultEmittedForCurrentActivation = false
                if (needsStop) {
                    sinksToDisable = bindings.values.mapNotNull { binding ->
                        binding.degradedForOverlap = false
                        binding.audioSink
                    }
                    if (sinksToDisable.isEmpty()) {
                        resetAllBindingTelemetryLocked()
                    }
                }
                if (wasUserEnabled) {
                    eventToEmit = SeparationPlaybackEvent.ExternalRouteBlocked(reason)
                }
            } else {
                activeExternalBlocks.remove(reason)
            }
            publishStateLocked()
        }

        for (sink in sinksToDisable) {
            sink.forceDisableImmediately()
        }
        eventToEmit?.let { _playbackEvents.tryEmit(it) }
    }

    override fun onAudioRouteChanged() {
        val sinks = synchronized(stateLock) {
            bindings.values.mapNotNull { it.audioSink }
        }
        for (sink in sinks) {
            sink.notifyAudioRouteChanged()
        }
    }

    override fun release() {
        var poolToClose: SeparationWorkerPool?
        val playersToDetach = ArrayList<Pair<Player, Player.Listener>>()

        synchronized(stateLock) {
            poolToClose = workerPool
            workerPool = null

            for (binding in bindings.values) {
                binding.closed = true
                binding.attachedPlayer?.let { p ->
                    binding.attachedPlayerListener?.let { l -> playersToDetach.add(p to l) }
                }
                binding.attachedPlayer = null
                binding.attachedPlayerListener = null
                binding.trackBridge = null
                binding.streamHandle = null
                binding.audioSink = null
                binding.overloadTracker = null
                binding.isPlaying = false
                binding.pausedRefillEligible.set(false)
            }
            bindings.clear()
            primaryBindingId = null
            userEnabled = false
            faultEmittedForCurrentActivation = false
            isMultiDeckOverlapActive = false
            overlapOverloadGraceUntilMs = Long.MIN_VALUE
            clearPublishedPerformanceLoadLocked()
            publishStateLocked()
        }

        synchronized(routeMonitorLock) {
            activeRouteMonitor?.stop()
            activeRouteMonitor = null
        }
        for ((player, listener) in playersToDetach) {
            detachPlayerListenerSafely(player, listener)
        }
        poolToClose?.shutdownBlocking()
    }

    // -------------------------------------------------------------------------
    // Public Control API (consumed by headless controller and tests)
    // -------------------------------------------------------------------------

    /**
     * Hydrates the persisted blend preference without emitting an unsupported-track notice.
     */
    fun restoreSavedBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        val sinksToUpdate: List<SourceSeparationAudioSink> = synchronized(stateLock) {
            savedBlend = sanitized
            liveBlend = sanitized
            val targets = if (userEnabled) {
                bindings.values.mapNotNull { it.audioSink }
            } else {
                emptyList()
            }
            publishStateLocked()
            targets
        }
        for (sink in sinksToUpdate) {
            sink.setUserBlend(sanitized, isCommit = false)
        }
    }

    /**
     * Enables or manually disables separation across all bound players.
     * Enabling automatically restores [PlaybackSeparationSnapshot.savedBlend]; manual disabling
     * updates [PlaybackSeparationSnapshot.userEnabled] to `false` immediately while letting active
     * sinks stay hot in `GRACE_UNITY` for `15 s`.
     */
    fun setEnabled(enabled: Boolean) {
        if (enabled) {
            var sinksToEnable: List<SourceSeparationAudioSink> = emptyList()
            var targetBlend = SourceSeparationMixCurve.DEFAULT_BLEND
            var blockEvent: SeparationPlaybackEvent? = null

            synchronized(stateLock) {
                if (activeExternalBlocks.isNotEmpty()) {
                    userEnabled = false
                    blockEvent = SeparationPlaybackEvent.ExternalRouteBlocked(activeExternalBlocks.first())
                } else {
                    userEnabled = true
                    liveBlend = savedBlend
                    targetBlend = savedBlend
                    faultEmittedForCurrentActivation = false
                    sinksToEnable = bindings.values.mapNotNull { binding ->
                        binding.degradedForOverlap = false
                        binding.unsupportedNoticeEmittedAsPrimary = false
                        binding.audioSink
                    }
                }
                publishStateLocked()
            }

            if (blockEvent != null) {
                _playbackEvents.tryEmit(blockEvent!!)
                return
            }
            for (sink in sinksToEnable) {
                sink.setSeparationEnabled(enabled = true, blend = targetBlend)
            }
        } else {
            var sinksToDisable: List<SourceSeparationAudioSink>
            var targetBlend: Float

            synchronized(stateLock) {
                userEnabled = false
                faultEmittedForCurrentActivation = false
                sinksToDisable = bindings.values.mapNotNull { binding ->
                    binding.degradedForOverlap = false
                    binding.audioSink
                }
                targetBlend = savedBlend
                if (sinksToDisable.isEmpty()) {
                    resetAllBindingTelemetryLocked()
                }
                publishStateLocked()
            }

            for (sink in sinksToDisable) {
                sink.setSeparationEnabled(enabled = false, blend = targetBlend)
            }
        }
    }

    /** Applies a live slider drag preview across all bound players without persisting [blend]. */
    fun previewBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        val sinks = synchronized(stateLock) {
            liveBlend = sanitized
            publishStateLocked()
            bindings.values.mapNotNull { it.audioSink }
        }
        for (sink in sinks) {
            sink.setUserBlend(sanitized, isCommit = false)
        }
    }

    /**
     * Commits a final slider position to [PlaybackSeparationSnapshot.savedBlend]. If separation is
     * currently enabled while the primary track is unsupported, emits an unsupported-track notice once.
     */
    fun commitBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        var sinks: List<SourceSeparationAudioSink>
        var unsupportedToEmit: SeparationUnsupportedReason? = null

        synchronized(stateLock) {
            savedBlend = sanitized
            liveBlend = sanitized
            sinks = bindings.values.mapNotNull { it.audioSink }
            val primary = primaryBindingLocked()
            if (userEnabled && primary?.phase == SeparationSessionPhase.BYPASS_UNSUPPORTED) {
                unsupportedToEmit =
                    primary.unsupportedReason ?: SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED
            }
            publishStateLocked()
        }

        for (sink in sinks) {
            sink.setUserBlend(sanitized, isCommit = true)
        }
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

    /** Immediately disables separation across all bound players and releases the shared session. */
    fun forceDisableNow() {
        val sinks = synchronized(stateLock) {
            userEnabled = false
            faultEmittedForCurrentActivation = false
            val targets = bindings.values.mapNotNull { binding ->
                binding.degradedForOverlap = false
                binding.audioSink
            }
            if (targets.isEmpty()) {
                resetAllBindingTelemetryLocked()
            }
            publishStateLocked()
            targets
        }
        for (sink in sinks) {
            sink.forceDisableImmediately()
        }
    }

    fun diagnosticTelemetry(): String = synchronized(stateLock) {
        if (bindings.isEmpty()) return@synchronized "unbound"
        val primary = primaryBindingLocked()
        if (bindings.size == 1) {
            return@synchronized primary?.audioSink?.diagnosticTelemetry() ?: "unbound"
        }
        bindings.values.joinToString(" | ") { binding ->
            val role = if (binding.id == primaryBindingId) "primary#${binding.id}" else "deck#${binding.id}"
            "$role(${binding.audioSink?.diagnosticTelemetry() ?: "unwrapped"})"
        }
    }

    // -------------------------------------------------------------------------
    // Internal Binding Lifecycle & State Aggregation
    // -------------------------------------------------------------------------

    private fun wrapAudioSinkForBinding(
        managed: ManagedBinding,
        delegate: AudioSink,
    ): AudioSink {
        val wetRing = WetStemRingBuffer()
        val overloadTracker = SeparationOverloadTracker(
            isOverloadSuppressed = ::isOverloadAutoDisableSuppressed,
        )
        val calibrator = DownstreamLatencyCalibrator()
        val bindingId = managed.id
        var sinkRef: SourceSeparationAudioSink? = null

        val pool = synchronized(stateLock) {
            check(!managed.closed && bindings[bindingId] === managed) {
                "SeparationPlaybackBinding#$bindingId has already been closed"
            }
            getOrCreateWorkerPoolLocked()
        }

        val previousStreamHandle = synchronized(stateLock) { managed.streamHandle }
        previousStreamHandle?.shutdownBlocking()

        val streamHandle = pool.registerStream(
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
                        allowSecondaryIsolation = false,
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
                        allowSecondaryIsolation = true,
                    )
                }

                override fun onRuntimeFault(detail: String?) {
                    handleFaultDisable(
                        bindingId = bindingId,
                        event = SeparationPlaybackEvent.RuntimeFaultDisabled(detail = detail),
                        alreadyStoppedInSink = false,
                        allowSecondaryIsolation = false,
                    )
                }
            },
        )

        val sink = SourceSeparationAudioSink(
            inner = delegate,
            trackBridge = managed.dynamicTrackBridge,
            passthroughProbe = passthroughProbe,
            workerExecutor = streamHandle,
            wetStemRingBuffer = wetRing,
            overloadTracker = overloadTracker,
            calibrator = calibrator,
            hiddenSeekPrerollController = managed.hiddenSeekPreroll,
            callbacks = object : SeparationSinkCallbacks {
                override fun onSessionPhaseChanged(
                    phase: SeparationSessionPhase,
                    isAudioOffloadBlocked: Boolean,
                ) {
                    var rearmSink: SourceSeparationAudioSink? = null
                    var rearmBlend = SourceSeparationMixCurve.DEFAULT_BLEND
                    synchronized(stateLock) {
                        val binding = bindings[bindingId] ?: return
                        if (binding.audioSink !== sinkRef) return
                        binding.phase = phase
                        binding.isOffloadBlocked = isAudioOffloadBlocked
                        binding.unsupportedReason = if (phase == SeparationSessionPhase.BYPASS_UNSUPPORTED) {
                            sinkRef?.currentUnsupportedReason ?: binding.unsupportedReason
                        } else {
                            binding.unsupportedNoticeEmittedAsPrimary = false
                            null
                        }
                        if (phase != SeparationSessionPhase.RUNNING_WET &&
                            phase != SeparationSessionPhase.PREFILLING
                        ) {
                            binding.cachedLoadPercent = null
                        }
                        if (phase == SeparationSessionPhase.IDLE &&
                            binding.degradedForOverlap &&
                            (!binding.isPlaying || !isMultiDeckOverlapActive) &&
                            userEnabled &&
                            activeExternalBlocks.isEmpty()
                        ) {
                            // Wait until the degraded deck pauses/resets or the multi-deck overlap
                            // finishes before re-arming it so a slower device does not thrash
                            // between BYPASS and RUN_WET mid-crossfade.
                            binding.degradedForOverlap = false
                            rearmSink = binding.audioSink
                            rearmBlend = liveBlend
                        }
                        syncPublishedPerformanceLoadLocked()
                        publishStateLocked()
                    }
                    rearmSink?.setSeparationEnabled(enabled = true, blend = rearmBlend)
                }

                override fun onPlaybackActiveChanged(isPlaying: Boolean) {
                    var sinksToRearm: List<SourceSeparationAudioSink> = emptyList()
                    var rearmBlend = SourceSeparationMixCurve.DEFAULT_BLEND
                    synchronized(stateLock) {
                        val binding = bindings[bindingId] ?: return
                        if (binding.audioSink !== sinkRef || binding.isPlaying == isPlaying) return
                        binding.isPlaying = isPlaying
                        val overlapRearm = updateOverlapStateLocked()
                        if (!isPlaying &&
                            binding.degradedForOverlap &&
                            binding.phase == SeparationSessionPhase.IDLE &&
                            userEnabled &&
                            activeExternalBlocks.isEmpty()
                        ) {
                            binding.degradedForOverlap = false
                            sinksToRearm = overlapRearm + listOfNotNull(binding.audioSink)
                        } else {
                            sinksToRearm = overlapRearm
                        }
                        rearmBlend = liveBlend
                        syncPublishedPerformanceLoadLocked(forceImmediateOnResume = isPlaying)
                        publishStateLocked()
                    }
                    for (sink in sinksToRearm) {
                        sink.setSeparationEnabled(enabled = true, blend = rearmBlend)
                    }
                }

                override fun onUnsupportedTrackBypassed(
                    reason: SeparationUnsupportedReason,
                    trigger: UnsupportedNoticeTrigger,
                ) {
                    val shouldEmit = synchronized(stateLock) {
                        val binding = bindings[bindingId] ?: return
                        if (binding.audioSink !== sinkRef) return
                        binding.unsupportedReason = reason
                        val isPrimary = binding.id == primaryBindingId
                        if (isPrimary) {
                            binding.unsupportedNoticeEmittedAsPrimary = true
                        }
                        publishStateLocked()
                        isPrimary
                    }
                    if (shouldEmit) {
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
                        allowSecondaryIsolation = true,
                    )
                }

                override fun onOverlapContention() {
                    handleOverlapContention(bindingId = bindingId)
                }

                override fun onSinkReleased() {
                    closeBinding(bindingId = bindingId, expectedSink = sinkRef)
                }
            },
            isPausedRefillEligible = managed.pausedRefillEligible::get,
            isOverloadAutoDisableSuppressed = ::isOverloadAutoDisableSuppressed,
            clockMs = clockMs,
            prefillMaxMs = prefillMaxMs,
            absorbLeadWaitMaxMs = absorbLeadWaitMaxMs,
            eosHardTimeoutMs = eosHardTimeoutMs,
            pausedRefillTargetUs = pausedRefillTargetUs,
            graceReleaseDelayMs = graceReleaseDelayMs,
        )
        sinkRef = sink

        var shouldActivateImmediately = false
        var initialBlend = SourceSeparationMixCurve.DEFAULT_BLEND
        var sinksToRearm: List<SourceSeparationAudioSink> = emptyList()
        synchronized(stateLock) {
            if (managed.closed || bindings[bindingId] !== managed) {
                streamHandle.shutdownBlocking()
                return sink
            }
            managed.streamHandle = streamHandle
            managed.audioSink = sink
            managed.overloadTracker = overloadTracker
            managed.isPlaying = false
            managed.phase = SeparationSessionPhase.IDLE
            managed.unsupportedReason = null
            managed.unsupportedNoticeEmittedAsPrimary = false
            managed.isOffloadBlocked = false
            managed.cachedLoadPercent = null
            managed.degradedForOverlap = false
            sinksToRearm = updateOverlapStateLocked()
            shouldActivateImmediately = userEnabled && activeExternalBlocks.isEmpty()
            initialBlend = liveBlend
            syncPublishedPerformanceLoadLocked()
            publishStateLocked()
        }

        if (shouldActivateImmediately) {
            sink.setSeparationEnabled(enabled = true, blend = initialBlend)
        }
        for (rearm in sinksToRearm) {
            rearm.setSeparationEnabled(enabled = true, blend = initialBlend)
        }
        return sink
    }

    private fun prepareHiddenSeekPrerollForBinding(
        managed: ManagedBinding,
        targetPositionMs: Long,
        trackKey: String?,
    ): Long? {
        val sink = synchronized(stateLock) {
            if (managed.closed || bindings[managed.id] !== managed) return null
            managed.audioSink
        } ?: return null
        if (!sink.canArmHiddenSeekPreroll()) {
            managed.hiddenSeekPreroll.cancel()
            return null
        }
        val request = managed.hiddenSeekPreroll.arm(targetPositionMs, trackKey) ?: return null
        if (SeparationDiagnostics.enabled) {
            SeparationDiagnostics.event(
                "HIDDEN_ARM",
                "binding=#${managed.id} targetMs=$targetPositionMs rawSeekMs=${request.rawSeekTargetMs} " +
                    "rawLeadMs=${targetPositionMs - request.rawSeekTargetMs} " +
                    "state=${sink.currentState}",
            )
        }
        return request.rawSeekTargetMs
    }

    private fun attachPlayerForBinding(managed: ManagedBinding, player: Player) {
        val listener = object : Player.Listener {
            override fun onEvents(player: Player, events: Player.Events) {
                managed.pausedRefillEligible.set(
                    player.playbackState == Player.STATE_READY &&
                        !player.playWhenReady &&
                        player.isCurrentMediaItemSeekable,
                )
            }
        }

        var prevPlayer: Player?
        var prevListener: Player.Listener?

        synchronized(stateLock) {
            if (managed.closed || bindings[managed.id] !== managed) return
            prevPlayer = managed.attachedPlayer
            prevListener = managed.attachedPlayerListener
            managed.attachedPlayer = player
            managed.attachedPlayerListener = listener
        }

        if (prevPlayer != null && prevListener != null) {
            detachPlayerListenerSafely(prevPlayer!!, prevListener!!)
        }

        ensureRouteMonitorStartedIfNeeded {
            synchronized(stateLock) { !managed.closed && managed.attachedPlayer === player }
        }

        managed.pausedRefillEligible.set(
            player.playbackState == Player.STATE_READY &&
                !player.playWhenReady &&
                player.isCurrentMediaItemSeekable,
        )
        player.addListener(listener)
    }

    private fun markBindingAsPrimary(bindingId: Long) {
        var delayedUnsupportedReason: SeparationUnsupportedReason? = null
        synchronized(stateLock) {
            val binding = bindings[bindingId] ?: return
            if (binding.closed) return
            primaryBindingId = bindingId
            if (userEnabled &&
                binding.phase == SeparationSessionPhase.BYPASS_UNSUPPORTED &&
                !binding.unsupportedNoticeEmittedAsPrimary
            ) {
                binding.unsupportedNoticeEmittedAsPrimary = true
                delayedUnsupportedReason =
                    binding.unsupportedReason ?: SeparationUnsupportedReason.FORMAT_OR_CHANNEL_UNSUPPORTED
            }
            syncPublishedPerformanceLoadLocked(forceImmediateOnResume = true)
            publishStateLocked()
        }
        delayedUnsupportedReason?.let { reason ->
            _playbackEvents.tryEmit(
                SeparationPlaybackEvent.UnsupportedTrackBypassed(
                    reason = reason,
                    trigger = UnsupportedNoticeTrigger.TRACK_CHANGED_TO_UNSUPPORTED,
                ),
            )
        }
    }

    private fun closeBinding(
        bindingId: Long,
        expectedSink: SourceSeparationAudioSink?,
    ) {
        var streamToStop: SeparationWorkerPool.StreamHandle? = null
        var playerToDetach: Player? = null
        var listenerToDetach: Player.Listener? = null
        var sinksToRearm: List<SourceSeparationAudioSink> = emptyList()
        var rearmBlend = SourceSeparationMixCurve.DEFAULT_BLEND

        synchronized(stateLock) {
            val existing = bindings[bindingId] ?: return
            // When triggered from AudioSink.release(), ignore stale sinks after wrapAudioSink() replacement.
            if (expectedSink != null && existing.audioSink !== expectedSink) return
            bindings.remove(bindingId)
            existing.closed = true
            existing.hiddenSeekPreroll.cancel()
            existing.isPlaying = false
            streamToStop = existing.streamHandle
            existing.streamHandle = null
            existing.audioSink = null
            existing.overloadTracker = null
            existing.trackBridge = null
            playerToDetach = existing.attachedPlayer
            listenerToDetach = existing.attachedPlayerListener
            existing.attachedPlayer = null
            existing.attachedPlayerListener = null
            existing.pausedRefillEligible.set(false)

            if (primaryBindingId == bindingId) {
                primaryBindingId = selectFallbackPrimaryIdLocked()
            }
            sinksToRearm = updateOverlapStateLocked()
            if (bindings.isEmpty()) {
                overlapOverloadGraceUntilMs = Long.MIN_VALUE
            }
            rearmBlend = liveBlend
            syncPublishedPerformanceLoadLocked(forceImmediateOnResume = true)
            publishStateLocked()
        }

        if (playerToDetach != null && listenerToDetach != null) {
            detachPlayerListenerSafely(playerToDetach!!, listenerToDetach!!)
        }
        streamToStop?.shutdownBlocking()
        for (sink in sinksToRearm) {
            sink.setSeparationEnabled(enabled = true, blend = rearmBlend)
        }
    }

    private fun detachPlayerListenerSafely(player: Player, listener: Player.Listener) {
        // Why looper check: AudioSink.release() runs on ExoPlayer's playback thread, whereas
        // ExoPlayer.removeListener() enforces applicationLooper affinity.
        val appLooper = runCatching { player.applicationLooper }.getOrNull()
        val currentLooper = runCatching { Looper.myLooper() }.getOrNull()
        if (appLooper != null && currentLooper != appLooper) {
            val posted = runCatching {
                Handler(appLooper).post { runCatching { player.removeListener(listener) } }
            }.getOrDefault(false)
            if (!posted) {
                runCatching { player.removeListener(listener) }
            }
        } else {
            runCatching { player.removeListener(listener) }
        }
    }

    private fun getOrCreateWorkerPoolLocked(): SeparationWorkerPool {
        val existing = workerPool
        if (existing != null) return existing
        return SeparationWorkerPool(
            runtimeProvider = runtimeProvider,
            modelRepository = modelRepository,
            graceTimerScheduler = graceTimerSchedulerFactory(),
            ownsGraceTimerScheduler = true,
            numCpuThreads = numCpuThreads,
            nanoTimeProvider = nanoTimeProvider,
            threadPrioritySetter = threadPrioritySetter,
        ).also { workerPool = it }
    }

    private fun ensureRouteMonitorStartedIfNeeded(stillAttachedCheck: () -> Boolean) {
        // Why routeMonitorLock: serializes start()/stop() so a concurrent release() can never run
        // stop() before start() and leave an orphan AudioDeviceCallback registered.
        synchronized(routeMonitorLock) {
            if (activeRouteMonitor != null) return
            if (autoMonitorAudioRouteChanges && stillAttachedCheck()) {
                val monitor = audioDeviceRouteMonitorFactory()
                if (monitor != null) {
                    monitor.start { onAudioRouteChanged() }
                    activeRouteMonitor = monitor
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Internal Test Seams
    // -------------------------------------------------------------------------

    internal fun isPausedRefillEligibleSnapshot(): Boolean = synchronized(stateLock) {
        primaryBindingLocked()?.pausedRefillEligible?.get() ?: false
    }

    internal fun activeBindingCount(): Int = synchronized(stateLock) { bindings.size }

    internal fun isOverloadAutoDisableSuppressed(nowMs: Long = clockMs()): Boolean {
        if (isMultiDeckOverlapActive) return true
        val graceUntil = overlapOverloadGraceUntilMs
        return graceUntil != Long.MIN_VALUE && (graceUntil - nowMs) > 0L
    }

    private fun isPipelineActivePhase(phase: SeparationSessionPhase): Boolean =
        phase == SeparationSessionPhase.LOADING_MODEL ||
            phase == SeparationSessionPhase.PREFILLING ||
            phase == SeparationSessionPhase.RUNNING_WET

    private fun updateOverlapStateLocked(): List<SourceSeparationAudioSink> {
        val nowOverlap = bindings.values.count { !it.closed && it.isPlaying } >= 2
        val wasOverlap = isMultiDeckOverlapActive
        if (nowOverlap) {
            isMultiDeckOverlapActive = true
            overlapOverloadGraceUntilMs = Long.MIN_VALUE
            return emptyList()
        }
        if (wasOverlap) {
            overlapOverloadGraceUntilMs = clockMs() + postOverlapOverloadGraceMs
            isMultiDeckOverlapActive = false
            if (userEnabled && activeExternalBlocks.isEmpty()) {
                return bindings.values.mapNotNull { binding ->
                    if (!binding.closed &&
                        binding.degradedForOverlap &&
                        binding.phase == SeparationSessionPhase.IDLE
                    ) {
                        binding.degradedForOverlap = false
                        binding.audioSink
                    } else {
                        null
                    }
                }
            }
        }
        return emptyList()
    }

    private fun shedSecondaryOverlappingBindingsLocked(): List<SourceSeparationAudioSink> {
        if (!userEnabled || !isMultiDeckOverlapActive) return emptyList()
        val primary = primaryBindingLocked()
        // Only shed secondary decks while the primary deck still holds separation; otherwise keep
        // the last remaining wet deck active (in PRIME_DRY/RUN_WET) so the shared native session
        // stays warm until overlap finishes and the promoted primary deck can be re-armed.
        if (primary == null || primary.closed || primary.degradedForOverlap) return emptyList()
        return bindings.values.mapNotNull { other ->
            if (other.id != primary.id &&
                !other.closed &&
                !other.degradedForOverlap &&
                isPipelineActivePhase(other.phase)
            ) {
                other.degradedForOverlap = true
                other.cachedLoadPercent = null
                other.overloadTracker?.clearOverloadStreaks()
                other.audioSink
            } else {
                null
            }
        }
    }

    private fun handleOverlapContention(bindingId: Long) {
        val sinksToStop = synchronized(stateLock) {
            val binding = bindings[bindingId] ?: return
            binding.overloadTracker?.clearOverloadStreaks()
            val shed = shedSecondaryOverlappingBindingsLocked()
            if (shed.isNotEmpty()) {
                syncPublishedPerformanceLoadLocked()
                publishStateLocked()
            }
            shed
        }
        for (sink in sinksToStop) {
            sink.forceDisableImmediately()
        }
    }

    private fun handleFaultDisable(
        bindingId: Long,
        event: SeparationPlaybackEvent,
        alreadyStoppedInSink: Boolean,
        allowSecondaryIsolation: Boolean,
    ) {
        var sinksToStop: List<SourceSeparationAudioSink> = emptyList()
        var sinkToRearm: SourceSeparationAudioSink? = null
        var rearmBlend = SourceSeparationMixCurve.DEFAULT_BLEND
        var shouldEmitEvent = false

        synchronized(stateLock) {
            val faultBinding = bindings[bindingId] ?: return
            val isOverload = event is SeparationPlaybackEvent.OverloadAutoDisabled
            val hasOtherActiveBinding = allowSecondaryIsolation &&
                bindingId != primaryBindingId &&
                bindings.values.any { other ->
                    other.id != bindingId &&
                        !other.closed &&
                        isPipelineActivePhase(other.phase)
                }

            if (hasOtherActiveBinding) {
                // During a temporary multi-deck overlap (e.g., crossfade), shed load on the
                // secondary deck first instead of disabling separation globally on the primary deck.
                faultBinding.degradedForOverlap = true
                faultBinding.cachedLoadPercent = null
                faultBinding.overloadTracker?.clearOverloadStreaks()
                if (!alreadyStoppedInSink) {
                    sinksToStop = listOfNotNull(faultBinding.audioSink)
                }
                syncPublishedPerformanceLoadLocked()
                publishStateLocked()
            } else if (isOverload && allowSecondaryIsolation && isOverloadAutoDisableSuppressed()) {
                // Why suppress global overload auto-disable during multi-deck overlap and its
                // post-overlap grace window: crossfades transiently double worker-thread load and
                // add dual-decode/tempo-sync overhead, so slower devices that run steady-state
                // single-deck separation cleanly should not be forced off globally. Brief dry
                // bleed during transitions is acceptable; shed secondary decks first and keep
                // global separation enabled until the post-overlap grace window expires.
                faultBinding.overloadTracker?.clearOverloadStreaks()
                val shed = shedSecondaryOverlappingBindingsLocked()
                sinksToStop = if (alreadyStoppedInSink) {
                    shed.filter { it !== faultBinding.audioSink }
                } else {
                    shed
                }
                if (alreadyStoppedInSink &&
                    !faultBinding.degradedForOverlap &&
                    userEnabled &&
                    activeExternalBlocks.isEmpty()
                ) {
                    // Close the rare race where the sink stopped itself right as a new overlap began.
                    sinkToRearm = faultBinding.audioSink
                    rearmBlend = liveBlend
                }
                if (shed.isNotEmpty()) {
                    syncPublishedPerformanceLoadLocked()
                    publishStateLocked()
                }
            } else {
                if (faultEmittedForCurrentActivation) return
                val wasActive = userEnabled || bindings.values.any { it.isOffloadBlocked }
                faultEmittedForCurrentActivation = true
                userEnabled = false
                sinksToStop = bindings.values.mapNotNull { b ->
                    b.degradedForOverlap = false
                    b.cachedLoadPercent = null
                    if (alreadyStoppedInSink && b.id == bindingId) null else b.audioSink
                }
                shouldEmitEvent = wasActive
                clearPublishedPerformanceLoadLocked()
                publishStateLocked()
            }
        }

        for (sink in sinksToStop) {
            sink.forceDisableImmediately()
        }
        sinkToRearm?.setSeparationEnabled(enabled = true, blend = rearmBlend)
        if (shouldEmitEvent) {
            _playbackEvents.tryEmit(event)
        }
    }

    private fun handlePerformanceLoadUpdated(bindingId: Long, loadPercent: Int?) {
        synchronized(stateLock) {
            val binding = bindings[bindingId] ?: return
            if (loadPercent == null) {
                binding.cachedLoadPercent = null
                val changed = syncPublishedPerformanceLoadLocked()
                if (changed) {
                    publishStateLocked()
                }
                return
            }

            when (binding.phase) {
                SeparationSessionPhase.PREFILLING -> {
                    binding.cachedLoadPercent = loadPercent
                }

                SeparationSessionPhase.RUNNING_WET -> {
                    binding.cachedLoadPercent = loadPercent
                    val primary = primaryBindingLocked()
                    if (primary == null || primary.phase != SeparationSessionPhase.RUNNING_WET || !primary.isPlaying) {
                        return
                    }
                    val aggregate = computeAggregateLoadLocked() ?: return
                    val nowMs = clockMs()
                    val firstReading = publishedPerformanceLoadPercent == null
                    val intervalElapsed = lastPerformanceLoadPublishMs == Long.MIN_VALUE ||
                        (nowMs - lastPerformanceLoadPublishMs) >= DEFAULT_PERFORMANCE_LOAD_PUBLISH_INTERVAL_MS
                    if (firstReading || (aggregate != publishedPerformanceLoadPercent && intervalElapsed)) {
                        publishedPerformanceLoadPercent = aggregate
                        lastPerformanceLoadPublishMs = nowMs
                        publishStateLocked()
                    }
                }

                else -> Unit
            }
        }
    }

    private fun syncPublishedPerformanceLoadLocked(forceImmediateOnResume: Boolean = false): Boolean {
        val before = publishedPerformanceLoadPercent
        val primary = primaryBindingLocked()
        when (primary?.phase) {
            SeparationSessionPhase.RUNNING_WET -> {
                if (!primary.isPlaying) {
                    clearPublishedPerformanceLoadLocked()
                } else {
                    val aggregate = computeAggregateLoadLocked()
                    if (aggregate != null && (publishedPerformanceLoadPercent == null || forceImmediateOnResume)) {
                        publishedPerformanceLoadPercent = aggregate
                        lastPerformanceLoadPublishMs = if (forceImmediateOnResume) Long.MIN_VALUE else clockMs()
                    } else if (aggregate == null) {
                        clearPublishedPerformanceLoadLocked()
                    }
                }
            }

            SeparationSessionPhase.PREFILLING -> {
                clearPublishedPerformanceLoadLocked()
            }

            else -> {
                clearPublishedPerformanceLoadLocked()
            }
        }
        return publishedPerformanceLoadPercent != before
    }

    private fun computeAggregateLoadLocked(): Int? {
        var total = 0
        var any = false
        for (binding in bindings.values) {
            if (!binding.closed &&
                binding.phase == SeparationSessionPhase.RUNNING_WET &&
                binding.isPlaying
            ) {
                val load = binding.cachedLoadPercent
                if (load != null) {
                    total += load
                    any = true
                }
            }
        }
        return if (any) total else null
    }

    private fun clearPublishedPerformanceLoadLocked() {
        publishedPerformanceLoadPercent = null
        lastPerformanceLoadPublishMs = Long.MIN_VALUE
    }

    private fun resetAllBindingTelemetryLocked() {
        for (binding in bindings.values) {
            binding.phase = SeparationSessionPhase.IDLE
            binding.unsupportedReason = null
            binding.unsupportedNoticeEmittedAsPrimary = false
            binding.isOffloadBlocked = false
            binding.cachedLoadPercent = null
            binding.degradedForOverlap = false
        }
        clearPublishedPerformanceLoadLocked()
    }

    private fun primaryBindingLocked(): ManagedBinding? {
        return primaryBindingId?.let { bindings[it] } ?: bindings.values.lastOrNull()
    }

    private fun selectFallbackPrimaryIdLocked(): Long? {
        return bindings.values.firstOrNull { !it.closed && it.isPlaying }?.id
            ?: bindings.values.lastOrNull { !it.closed }?.id
    }

    private fun publishStateLocked() {
        val primary = primaryBindingLocked()
        val anyOffloadBlocked = bindings.values.any { !it.closed && it.isOffloadBlocked }
        val blockSnapshot = activeExternalBlocks.toSet()
        val current = PlaybackSeparationSnapshot(
            userEnabled = userEnabled,
            isPlaying = primary?.isPlaying ?: false,
            sessionPhase = primary?.phase ?: SeparationSessionPhase.IDLE,
            unsupportedReason = primary?.unsupportedReason,
            performanceLoadPercent = publishedPerformanceLoadPercent,
            savedBlend = savedBlend,
            liveBlend = liveBlend,
            isAudioOffloadBlocked = anyOffloadBlocked,
            externalBlockReasons = blockSnapshot,
        )
        _snapshot.value = current
        _isAudioOffloadBlocked.value = anyOffloadBlocked
    }

    companion object {
        const val DEFAULT_PERFORMANCE_LOAD_PUBLISH_INTERVAL_MS: Long = 350L

        /**
         * Extra grace period after concurrent multi-deck playback ends during which global overload
         * auto-disable stays suppressed so slower devices can drain queued worker blocks and settle
         * CPU/tempo-sync contention before single-deck overload enforcement resumes.
         */
        const val DEFAULT_POST_OVERLAP_OVERLOAD_GRACE_MS: Long = 4_000L
    }
}
