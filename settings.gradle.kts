pluginManagement {
    // Why allow overriding AGP: Gradle composite builds forbid mixing multiple Android Gradle
    // plugin versions (AgpVersionCompatibilityRule). Hosts on a different AGP patch/minor can set
    // `systemProp.separation.agpVersion=<version>` in their root gradle.properties (or pass
    // `-Pseparation.agpVersion=<version>`) while keeping standalone builds pinned to libs.versions.toml.
    val overrideAgpVersion = providers.gradleProperty("separation.agpVersion").orNull
        ?.trim()?.takeIf { it.isNotEmpty() }
        ?: providers.systemProperty("separation.agpVersion").orNull
            ?.trim()?.takeIf { it.isNotEmpty() }
    if (overrideAgpVersion != null) {
        resolutionStrategy {
            eachPlugin {
                // Only rewrite versioned declarations (root build.gradle.kts); subprojects use
                // versionless `id("com.android.library")` to inherit the root classpath cleanly.
                if (requested.id.id.startsWith("com.android.") && requested.version != null) {
                    useVersion(overrideAgpVersion)
                }
            }
        }
    }
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "media3-causal-separation"
include(":separation-core")
include(":separation-media3")
include(":separation-model-download")
