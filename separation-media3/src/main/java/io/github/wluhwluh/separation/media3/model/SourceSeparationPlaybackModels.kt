package io.github.wluhwluh.separation.media3.model

import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve

/**
 * Coarse session phase exposed to UI / playback observers.
 */
enum class SeparationSessionPhase {
    IDLE,
    LOADING_MODEL,
    PREFILLING,
    RUNNING_WET,
    GRACE_UNITY,
    BYPASS_UNSUPPORTED,
    DEGRADED,
}

/**
 * Reason why the current track entered [SeparationSessionPhase.BYPASS_UNSUPPORTED].
 */
enum class SeparationUnsupportedReason {
    FORMAT_OR_CHANNEL_UNSUPPORTED,
    PASSTHROUGH_NO_PCM_FALLBACK,
    OPUS_AMBISONICS,
}

/**
 * Interaction point that triggered an unsupported-track user notification.
 */
enum class UnsupportedNoticeTrigger {
    ENABLED_ON_UNSUPPORTED_TRACK,
    TRACK_CHANGED_TO_UNSUPPORTED,
    BLEND_COMMITTED_WHILE_UNSUPPORTED,
}

/**
 * Reason why an external host route or policy currently blocks real-time source separation.
 */
enum class SeparationExternalBlockReason {
    BIT_PERFECT,
    REMOTE_OUTPUT,
    HOST_POLICY,
}

/**
 * Transient one-shot playback events consumed on the main thread for host-formatted user feedback.
 *
 * Why structured events without strings: `:separation-media3` contains zero `res/` strings so
 * host applications localize and format messages in their own style.
 */
sealed interface SeparationPlaybackEvent {
    data class UnsupportedTrackBypassed(
        val reason: SeparationUnsupportedReason,
        val trigger: UnsupportedNoticeTrigger,
    ) : SeparationPlaybackEvent

    data class OverloadAutoDisabled(
        val consecutiveOverloadBlocks: Int,
        val lastElapsedMs: Double,
        val effectiveBudgetMs: Double,
    ) : SeparationPlaybackEvent

    data class SessionInitFailed(
        val reason: SessionCreationFailureReason,
        val detail: String? = null,
    ) : SeparationPlaybackEvent

    data class RuntimeFaultDisabled(
        val detail: String? = null,
    ) : SeparationPlaybackEvent

    data class ExternalRouteBlocked(
        val reason: SeparationExternalBlockReason,
    ) : SeparationPlaybackEvent
}

/**
 * Host-neutral headless controller state aggregating playback separation status, persisted mix
 * blend, and local model availability and transfer progress.
 */
data class SourceSeparationState(
    val enabled: Boolean = false,
    val isPlaying: Boolean = false,
    val sessionPhase: SeparationSessionPhase = SeparationSessionPhase.IDLE,
    val unsupportedReason: SeparationUnsupportedReason? = null,
    val performanceLoadPercent: Int? = null,
    val savedBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND,
    val liveBlend: Float = SourceSeparationMixCurve.DEFAULT_BLEND,
    val localModelState: LocalModelState = LocalModelState.Missing,
    val transferState: ModelTransferState = ModelTransferState.Idle,
    val isHydrating: Boolean = true,
    val externalBlockReasons: Set<SeparationExternalBlockReason> = emptySet(),
) {
    /** Whether any external route or host policy (e.g. Bit-Perfect, Cast) currently blocks separation. */
    val isExternallyBlocked: Boolean
        get() = externalBlockReasons.isNotEmpty()

    /** Whether a local model artifact exists on disk and can be passed to session creation. */
    val isModelReady: Boolean
        get() = localModelState.isAvailableForSession

    /** Whether separation can currently be enabled. */
    val isReadyToEnable: Boolean
        get() = isModelReady

    /**
     * Whether the installed local model SHA-256 differs from the host-pinned release digest
     * (informational only; never blocks using a custom compatible model).
     */
    val hasCustomModelHashMismatch: Boolean
        get() = (localModelState as? LocalModelState.Present)?.hashMatchStatus ==
            HashMatchStatus.MISMATCH_WITH_PINNED

    /** Whether a model download or local file import is currently in progress. */
    val isTransferringModel: Boolean
        get() = transferState is ModelTransferState.Transferring

    /** Whether separation is enabled while the current track is bypassed as unsupported. */
    val isUnsupportedTrack: Boolean
        get() = enabled && sessionPhase == SeparationSessionPhase.BYPASS_UNSUPPORTED
}
