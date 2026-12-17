package io.github.wluhwluh.separation.media3.playback

import android.net.Uri
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.media3.model.SeparationSessionPhase
import io.github.wluhwluh.separation.media3.model.SourceSeparationState
import io.github.wluhwluh.separation.media3.preferences.SourceSeparationPreferencesStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Headless [SourceSeparationController] aggregating [PlaybackSeparationCoordinator],
 * [SourceSeparationModelRepository], and [SourceSeparationPreferencesStore].
 *
 * App-specific UI preferences belong in the host layer on top of [state].
 */
class RealSourceSeparationController(
    private val coordinator: PlaybackSeparationCoordinator,
    private val modelRepository: SourceSeparationModelRepository,
    private val preferencesStore: SourceSeparationPreferencesStore,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) : SourceSeparationController {

    private data class LocalControllerState(
        val localModelState: LocalModelState = LocalModelState.Missing,
        val isHydrating: Boolean = true,
    )

    private val scope = CoroutineScope(SupervisorJob() + ioDispatcher)
    private val _localState = MutableStateFlow(LocalControllerState())

    private val modelOpLock = Any()
    private val persistBlendMutex = Mutex()

    private val closed = AtomicBoolean(false)
    private val hasLocalBlendMutation = AtomicBoolean(false)
    private val latestBlendToPersist = AtomicReference<Float?>(null)

    private var lastPersistedBlend: Float? = null
    private var activeModelOpJob: Job? = null

    override val state: StateFlow<SourceSeparationState> = combine(
        coordinator.snapshot,
        modelRepository.transferState,
        _localState,
        ::buildState,
    ).stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = buildState(
            playback = coordinator.snapshot.value,
            transfer = modelRepository.transferState.value,
            local = _localState.value,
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

            val initialModelState = runCatching {
                modelRepository.inspectLocalModel()
            }.getOrDefault(LocalModelState.Missing)
            _localState.update {
                it.copy(
                    localModelState = initialModelState,
                    isHydrating = false,
                )
            }
        }
    }

    override fun setEnabled(enabled: Boolean) {
        if (!enabled) {
            coordinator.setEnabled(false)
            return
        }
        if (!_localState.value.localModelState.isAvailableForSession) {
            return
        }
        coordinator.setEnabled(true)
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

    override fun refreshModelState() {
        if (closed.get()) return
        scope.launch(ioDispatcher) {
            val modelState = runCatching { modelRepository.inspectLocalModel() }
                .getOrElse { _localState.value.localModelState }
            _localState.update { it.copy(localModelState = modelState) }
        }
    }

    override fun downloadOfficialModel() {
        launchModelTransfer { modelRepository.downloadOfficialModel() }
    }

    override fun downloadModelFromUrl(url: String) {
        launchModelTransfer { modelRepository.downloadModelFromUrl(url) }
    }

    override fun importLocalModel(uri: Uri) {
        launchModelTransfer { modelRepository.importLocalModel(uri) }
    }

    override fun cancelModelTransfer() {
        modelRepository.cancelTransfer()
    }

    override fun deleteModel() {
        coordinator.forceDisableNow()
        modelRepository.cancelTransfer()
        synchronized(modelOpLock) {
            if (closed.get()) return
            val previous = activeModelOpJob
            activeModelOpJob = scope.launch(ioDispatcher) {
                previous?.cancelAndJoin()
                runCatching { modelRepository.deleteLocalModel() }
                val updatedModel = runCatching {
                    modelRepository.inspectLocalModel()
                }.getOrElse { LocalModelState.Missing }
                _localState.update { it.copy(localModelState = updatedModel) }
            }
        }
    }

    override fun close() {
        if (closed.getAndSet(true)) return
        scope.cancel()
    }

    private fun launchModelTransfer(block: suspend () -> Result<LocalModelState.Present>) {
        synchronized(modelOpLock) {
            if (closed.get() || activeModelOpJob?.isActive == true) return
            activeModelOpJob = scope.launch(ioDispatcher) {
                var succeeded = false
                var presentModel: LocalModelState.Present? = null
                try {
                    val result = block()
                    succeeded = result.isSuccess
                    presentModel = result.getOrNull()
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } finally {
                    if (!closed.get()) {
                        withContext(NonCancellable) {
                            if (succeeded &&
                                coordinator.snapshot.value.sessionPhase != SeparationSessionPhase.IDLE
                            ) {
                                coordinator.forceDisableNow()
                            }
                            val updatedModel = presentModel ?: runCatching {
                                modelRepository.inspectLocalModel()
                            }.getOrElse { _localState.value.localModelState }
                            _localState.update { it.copy(localModelState = updatedModel) }
                        }
                    }
                }
            }
        }
    }

    private fun buildState(
        playback: PlaybackSeparationSnapshot,
        transfer: ModelTransferState,
        local: LocalControllerState,
    ): SourceSeparationState = SourceSeparationState(
        enabled = playback.userEnabled,
        isPlaying = playback.isPlaying,
        sessionPhase = playback.sessionPhase,
        unsupportedReason = playback.unsupportedReason,
        performanceLoadPercent = playback.performanceLoadPercent,
        savedBlend = playback.savedBlend,
        liveBlend = playback.liveBlend,
        localModelState = local.localModelState,
        transferState = transfer,
        isHydrating = local.isHydrating,
        externalBlockReasons = playback.externalBlockReasons,
    )
}
