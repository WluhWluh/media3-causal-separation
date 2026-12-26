package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.media3.model.SourceSeparationState
import io.github.wluhwluh.separation.media3.preferences.SourceSeparationPreferencesStore
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Headless [SourceSeparationController] aggregating [PlaybackSeparationCoordinator] and
 * [SourceSeparationPreferencesStore].
 *
 * App-specific UI preferences belong in the host layer on top of [state].
 */
class RealSourceSeparationController(
    private val coordinator: PlaybackSeparationCoordinator,
    private val preferencesStore: SourceSeparationPreferencesStore,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) : SourceSeparationController {

    private val scope = CoroutineScope(SupervisorJob() + ioDispatcher)
    private val _isHydrating = MutableStateFlow(true)

    private val persistBlendMutex = Mutex()
    private val closed = AtomicBoolean(false)
    private val hasLocalBlendMutation = AtomicBoolean(false)
    private val latestBlendToPersist = AtomicReference<Float?>(null)
    private var lastPersistedBlend: Float? = null

    override val state: StateFlow<SourceSeparationState> = combine(
        coordinator.snapshot,
        _isHydrating,
        ::buildState,
    ).stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = buildState(
            playback = coordinator.snapshot.value,
            isHydrating = _isHydrating.value,
        ),
    )

    init {
        scope.launch(ioDispatcher) {
            val persistedBlend = runCatching {
                preferencesStore.readSavedBlend()
            }.getOrDefault(SourceSeparationMixCurve.DEFAULT_BLEND)
            if (!hasLocalBlendMutation.get()) {
                coordinator.restoreSavedBlend(persistedBlend)
            }
            _isHydrating.value = false
        }
    }

    override fun setEnabled(enabled: Boolean) {
        coordinator.setEnabled(enabled)
    }

    override fun previewBlend(blend: Float) {
        hasLocalBlendMutation.set(true)
        coordinator.previewBlend(blend)
    }

    override fun commitBlend(blend: Float) {
        val sanitized = SourceSeparationMixCurve.sanitizeBlend(blend)
        hasLocalBlendMutation.set(true)
        latestBlendToPersist.set(sanitized)
        coordinator.commitBlend(sanitized)
        if (closed.get()) return
        scope.launch(ioDispatcher) {
            persistBlendMutex.withLock {
                val target = latestBlendToPersist.get() ?: return@withLock
                if (lastPersistedBlend == target) return@withLock
                runCatching {
                    preferencesStore.writeSavedBlend(target)
                    lastPersistedBlend = target
                }
            }
        }
    }

    override fun resetBlend() {
        commitBlend(SourceSeparationMixCurve.DEFAULT_BLEND)
    }

    override fun forceDisableNow() {
        coordinator.forceDisableNow()
    }

    override fun close() {
        if (closed.getAndSet(true)) return
        scope.cancel()
    }

    private fun buildState(
        playback: PlaybackSeparationSnapshot,
        isHydrating: Boolean,
    ): SourceSeparationState = SourceSeparationState(
        enabled = playback.userEnabled,
        isPlaying = playback.isPlaying,
        sessionPhase = playback.sessionPhase,
        unsupportedReason = playback.unsupportedReason,
        performanceLoadPercent = playback.performanceLoadPercent,
        savedBlend = playback.savedBlend,
        liveBlend = playback.liveBlend,
        isHydrating = isHydrating,
        externalBlockReasons = playback.externalBlockReasons,
    )
}
