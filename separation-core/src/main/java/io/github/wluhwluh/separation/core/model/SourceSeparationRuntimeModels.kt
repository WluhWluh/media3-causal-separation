package io.github.wluhwluh.separation.core.model

enum class SessionCreationFailureReason {
    MODEL_FILE_MISSING,
    INVALID_TFLITE_FORMAT,
    MODEL_CONTRACT_MISMATCH,
    RUNTIME_UNAVAILABLE,
    SESSION_INIT_FAILED,
}

class SessionCreationException(
    val reason: SessionCreationFailureReason,
    message: String,
    cause: Throwable? = null,
) : Exception(message, cause)
