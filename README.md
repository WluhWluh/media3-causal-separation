# media3-causal-separation

Headless, UI-agnostic, real-time causal vocal/accompaniment source separation library for Android and Jetpack Media3 (`ExoPlayer`).

## Modules

- `:separation-core`: Causal streaming BS-LocoRG DSP (`1..24` channels, scale-equivariant No-AGC FP32 unit-RMS boundary, `lr_rel` + BS40 transient envelope, `0`-offset WOLA, exact rational polyphase Kaiser-sinc resampler), TFLite FlatBuffer I/O & custom-op contract preflight (file & in-memory `ByteArray`), read-only `SeparationModelSource` (`fromAsset`, `fromFile`, `fromBytes`), and self-contained 4-ABI C++ NEON/SSE2 native DSP + XNNPACK runtime (`bs-locorg-cpu-runtime`, Apache-2.0, `~0.96 MiB` gzipped across all 4 ABIs). **Zero network/OkHttp, zero Media3, zero UI, and zero Google Play Services dependencies.**
- `:separation-media3`: Drop-in Media3 real-time `ForwardingAudioSink` + `TrackSelector` integration preserving downstream `AudioProcessor`s (`ReplayGain`, `Balance`, `SkipSilence`, `Sonic`), `AudioEffect`/EQ sessions, `audioFloatOutput`, gapless transitions, paused in-memory stem/dry remix, paused zero-offset refill, and calibrated low-latency live blend mixing, plus a lean DI-free headless controller backed by `SeparationModelSource`. Zero UI, zero network, and zero localized string resources.
- `:separation-model-download` *(optional)*: HTTPS model download (with optional GitHub mirror fallback via OkHttp), SAF local `.tflite` import, SHA-256 verification, `noBackupFilesDir` disk slot repository (`RealSourceSeparationModelRepository`), and `RepositoryModelSource` adapter bridging downloaded models into `:separation-media3`. Hosts bundling compliant weights inside APK `assets/` do not need to depend on this module.

## Model Contract & Bundled Asset Loading

This library freezes the **model I/O, custom-op, and DSP contract** (`causal-bs-locorg-v2`, `L = 4` causal lookahead / `3,584`-sample `~81.27 ms` algorithmic delay), without bundling or hardcoding any third-party model URL or checksum.

Models must be exported with `--runtime-preset custom` (containing single-partition `BsLocoRGMinGruScan` and `BsLocoRGRope` ops and FlatBuffer `Model.description` matching `causal-bs-locorg-v2;la=4`), supporting both `FP16` and per-channel `INT8` weight-only (`DEQUANTIZE` v4) weights.

When bundling weights directly inside the host APK (`app/src/main/assets/models/<model>.tflite`), keep Gradle's default APK ZIP compression (do **not** add `noCompress += "tflite"`) and use `Media3SourceSeparation.createFromAsset(...)`: the compressed asset is inflated straight into memory via `nativeCreateFromBuffer` with **zero temporary disk writes and zero duplicate flash storage**.

## Quick Start (Bundled Asset in Media3 / ExoPlayer)

The API uses a single orthogonal model for both single-player and multi-player hosts: one global `SourceSeparationPlaybackHooks` coordinator and one `SeparationPlaybackBinding` per `ExoPlayer` instance. All bindings share a single native inference session, model weight allocation, and worker thread; recurrent-cache slots start at **1 slot (`~1.44 MiB` ping-pong)** and grow lazily on demand (up to `24` channel pairs) without clearing warm caches.

```kotlin
val separation = Media3SourceSeparation.createFromAsset(
    context = applicationContext,
    assetPath = "models/bs_locorg_v2.tflite",
)
val hooks = separation.playbackHooks
val binding = hooks.createBinding(isPrimary = true)

val renderersFactory = object : DefaultRenderersFactory(context) {
    override fun buildAudioSink(
        context: Context,
        enableFloatOutput: Boolean,
        enableAudioOutputPlaybackParams: Boolean,
    ): AudioSink {
        val baseSink = DefaultAudioSink.Builder(context)
            .setAudioProcessors(arrayOf(/* your AudioProcessors */))
            .setEnableFloatOutput(enableFloatOutput)
            .setEnableAudioOutputPlaybackParameters(enableAudioOutputPlaybackParams)
            .build()
        return binding.wrapAudioSink(baseSink)
    }
}

val player = ExoPlayer.Builder(context, renderersFactory)
    .setTrackSelector(binding.createTrackSelector(context))
    .build()
binding.attachPlayer(player)
```

### Optional Downloadable / SAF-Imported Models (`:separation-model-download`)

Hosts that want runtime model downloads or Storage Access Framework `.tflite` imports can additionally depend on `:separation-model-download` and bridge `RealSourceSeparationModelRepository` via `RepositoryModelSource`:

```kotlin
val repository = RealSourceSeparationModelRepository(
    context = applicationContext,
    pinnedSpec = modelSpec, // or null for custom URL / local import only
)
val separation = Media3SourceSeparation.create(
    context = applicationContext,
    modelSource = RepositoryModelSource(repository),
)
```

### Multi-Deck Crossfade & Dynamic Multi-Player Support

For dual-deck crossfade engines (e.g. `playerA` / `playerB` role swaps) or dynamic secondary players, create one `SeparationPlaybackBinding` per `ExoPlayer`:

```kotlin
val deckA = hooks.createBinding(isPrimary = true)
val deckB = hooks.createBinding(isPrimary = false)

// Wire each deck's RenderersFactory.buildAudioSink() via deckA.wrapAudioSink(...) / deckB.wrapAudioSink(...)
// and each ExoPlayer.Builder via deckA.createTrackSelector(context) / deckB.createTrackSelector(context).
deckA.attachPlayer(playerA)
deckB.attachPlayer(playerB)

// When decks swap roles during a crossfade:
deckB.markAsPrimary()

// When a standby/outgoing player is released or rebuilt (also auto-closed idempotently on AudioSink.release()):
deckA.close()
```

### Integration Notes

- **JVM Target**: All modules emit **JVM 17 bytecode** without pinning a rigid JDK toolchain version, supporting both JDK 17 and JDK 21 host / CI / F-Droid environments.
- **Audio Offload**: Combine user offload preference with `hooks.isAudioOffloadBlocked` via `effectiveAudioOffloadFlow(...)` (automatically aggregated across all active bindings).
- **External Route Blocking**: Call `hooks.setExternalBlock(reason, active)` with `SeparationExternalBlockReason.BIT_PERFECT`, `REMOTE_OUTPUT`, or `HOST_POLICY` (reflected in `state.externalBlockReasons` / `state.isExternallyBlocked` and surfaced via `SeparationPlaybackEvent.ExternalRouteBlocked(reason)`).
- **Audio Route Changes**: By default (`autoMonitorAudioRouteChanges = true`), attaching a player registers an `AudioManager.AudioDeviceCallback` and unregisters it on `release()`. Hosts with custom active-route observers can additionally call `hooks.onAudioRouteChanged()`.
- **Custom `DefaultTrackSelector` Subclasses**: Compose `SeparationTrackSelectorHelper` in your own `DefaultTrackSelector` subclass and register it per player with `binding.attachTrackBridge(helper)`.
- **Custom Software PCM Decoders**: Supply `localPcmDecoderProbe = LocalPcmDecoderProbe { mime -> ... }` in `Media3SourceSeparationConfig`. Optional Media3/Jellyfin FFmpeg decoder libraries are detected safely via reflection by default (`useReflectiveFfmpegFallback = true`).
- **User Notifications & Localization**: Collect `hooks.playbackEvents` and map each `SeparationPlaybackEvent` to localized UI feedback in the host app.
- **Lifecycle**: Call `binding.close()` when disposing an individual player (also triggered automatically and idempotently by `AudioSink.release()`), `hooks.release()` when tearing down the player service, and `separation.close()` when disposing the facade.

## Building from Source (Composite Build / F-Droid)

In your app's `settings.gradle.kts`, include this repository (e.g. via Git Submodule) using Gradle Composite Build:

```kotlin
includeBuild("third_party/media3-causal-separation") {
    dependencySubstitution {
        substitute(module("io.github.wluhwluh:separation-core")).using(project(":separation-core"))
        substitute(module("io.github.wluhwluh:separation-media3")).using(project(":separation-media3"))
        substitute(module("io.github.wluhwluh:separation-model-download")).using(project(":separation-model-download"))
    }
}
```

Host build-environment overrides (without editing the submodule):
- **AGP version**: set `systemProp.separation.agpVersion=<host-agp-version>` in the host's root `gradle.properties` (or pass `-Pseparation.agpVersion=<version>`).
- **NDK version**: set `systemProp.separation.ndkVersion=<host-ndk-version>` (or `-Pseparation.ndkVersion=<version>`) to match CI or F-Droid's preinstalled LTS NDK (e.g. `27.2.12479018` / `28.2.13676358` / `30.0.16248370`).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
