package io.github.wluhwluh.separation.download.repository

import io.github.wluhwluh.separation.core.model.ResolvedModelPayload
import io.github.wluhwluh.separation.core.model.SeparationModelSource
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.download.model.LocalModelState

/**
 * Adapts a disk-backed [SourceSeparationModelRepository] into a [SeparationModelSource] so host
 * apps opting into `:separation-model-download` can pass downloaded or SAF-imported models straight
 * into `:separation-media3`.
 */
class RepositoryModelSource(
    private val repository: SourceSeparationModelRepository,
) : SeparationModelSource {

    override suspend fun resolve(): ResolvedModelPayload {
        val state = repository.inspectLocalModel()
        val present = state as? LocalModelState.Present
            ?: throw SessionCreationException(
                reason = SessionCreationFailureReason.MODEL_FILE_MISSING,
                message = "Local separation model file is missing",
            )
        return ResolvedModelPayload.FilePath(present.file)
    }
}
