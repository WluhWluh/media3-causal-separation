package io.github.wluhwluh.separation.media3

import android.content.Context
import androidx.annotation.OptIn
import androidx.media3.common.util.UnstableApi
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.repository.RealSourceSeparationModelRepository
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.NativeCpuRuntimeProvider
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.playback.DefaultPassthroughFallbackProbe
import io.github.wluhwluh.separation.media3.playback.LocalPcmDecoderProbe
import io.github.wluhwluh.separation.media3.playback.PassthroughFallbackProbe
import io.github.wluhwluh.separation.media3.playback.PlaybackSeparationCoordinator
import io.github.wluhwluh.separation.media3.playback.RealSourceSeparationController
import io.github.wluhwluh.separation.media3.playback.SourceSeparationController
import io.github.wluhwluh.separation.media3.playback.SourceSeparationPlaybackHooks
import io.github.wluhwluh.separation.media3.preferences.DataStoreSourceSeparationPreferencesStore
import io.github.wluhwluh.separation.media3.preferences.SourceSeparationPreferencesStore
import java.io.File

/**
 * Configuration for [Media3SourceSeparation.create].
 *
 * Why [pinnedModelSpec] has no default value: the library deliberately avoids bundling or
 * defaulting to any third-party model URL or SHA-256 checksum. Hosts must explicitly supply a
 * [PinnedReleaseModelSpec] for verified official downloads, or pass `null` when supporting only
 * custom URL / local SAF model imports.
 *
 * @property mirrorPrefixes Optional ordered list of HTTPS mirror prefixes applied when fetching
 *   from GitHub release URLs. `null` uses the library's built-in mirror list; `emptyList()`
 *   disables mirrors and downloads directly.
 */
data class Media3SourceSeparationConfig(
    val pinnedModelSpec: PinnedReleaseModelSpec?,
    val modelStorageDir: File? = null,
    val mirrorPrefixes: List<String>? = null,
    val numCpuThreads: Int? = null,
    val localPcmDecoderProbe: LocalPcmDecoderProbe? = null,
    val useReflectiveFfmpegFallback: Boolean = true,
    val autoMonitorAudioRouteChanges: Boolean = true,
    val preferencesStore: SourceSeparationPreferencesStore? = null,
    val passthroughFallbackProbe: PassthroughFallbackProbe? = null,
)

/**
 * DI-free public facade bundling the Media3 playback hooks, headless controller, and core
 * model/runtime dependencies for straightforward integration into any Media3 (`ExoPlayer`) app.
 */
@OptIn(UnstableApi::class)
class Media3SourceSeparation internal constructor(
    val runtimeProvider: SourceSeparationRuntimeProvider,
    val modelRepository: SourceSeparationModelRepository,
    val preferencesStore: SourceSeparationPreferencesStore,
    val coordinator: PlaybackSeparationCoordinator,
    val controller: SourceSeparationController,
) : AutoCloseable {

    val playbackHooks: SourceSeparationPlaybackHooks
        get() = coordinator

    override fun close() {
        controller.close()
        coordinator.release()
        runtimeProvider.release()
    }

    companion object {
        @JvmStatic
        fun create(
            context: Context,
            pinnedModelSpec: PinnedReleaseModelSpec?,
        ): Media3SourceSeparation = create(
            context = context,
            config = Media3SourceSeparationConfig(pinnedModelSpec = pinnedModelSpec),
        )

        @JvmStatic
        fun create(
            context: Context,
            config: Media3SourceSeparationConfig,
        ): Media3SourceSeparation {
            val appContext = context.applicationContext
            val runtimeProvider = NativeCpuRuntimeProvider()
            val storageDir = config.modelStorageDir
            val mirrors = config.mirrorPrefixes
            val modelRepository = when {
                storageDir != null && mirrors != null -> RealSourceSeparationModelRepository(
                    context = appContext,
                    pinnedSpec = config.pinnedModelSpec,
                    storageDir = storageDir,
                    mirrorPrefixes = mirrors,
                )
                storageDir != null -> RealSourceSeparationModelRepository(
                    context = appContext,
                    pinnedSpec = config.pinnedModelSpec,
                    storageDir = storageDir,
                )
                mirrors != null -> RealSourceSeparationModelRepository(
                    context = appContext,
                    pinnedSpec = config.pinnedModelSpec,
                    mirrorPrefixes = mirrors,
                )
                else -> RealSourceSeparationModelRepository(
                    context = appContext,
                    pinnedSpec = config.pinnedModelSpec,
                )
            }
            val preferencesStore = config.preferencesStore
                ?: DataStoreSourceSeparationPreferencesStore(appContext)
            val probe = config.passthroughFallbackProbe ?: DefaultPassthroughFallbackProbe(
                extraProbe = config.localPcmDecoderProbe,
                useReflectiveFfmpegFallback = config.useReflectiveFfmpegFallback,
            )
            val coordinator = PlaybackSeparationCoordinator(
                context = appContext,
                runtimeProvider = runtimeProvider,
                modelRepository = modelRepository,
                passthroughProbe = probe,
                numCpuThreads = config.numCpuThreads,
                autoMonitorAudioRouteChanges = config.autoMonitorAudioRouteChanges,
            )
            val controller = RealSourceSeparationController(
                coordinator = coordinator,
                modelRepository = modelRepository,
                preferencesStore = preferencesStore,
            )
            return Media3SourceSeparation(
                runtimeProvider = runtimeProvider,
                modelRepository = modelRepository,
                preferencesStore = preferencesStore,
                coordinator = coordinator,
                controller = controller,
            )
        }
    }
}
