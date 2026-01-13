"""Custom exceptions for the Soundcharts Forecast application."""

import traceback
from typing import Any


class SoundchartsForecastError(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, details: Any = None, cause: Exception | None = None):
        self.message = message
        self.details = details
        self.cause = cause
        self.traceback_str: str | None = None
        
        # Capture traceback if there's a cause
        if cause is not None:
            self.traceback_str = ''.join(traceback.format_tb(cause.__traceback__))
        
        super().__init__(self.message)

    def __str__(self) -> str:
        parts = [self.message]
        if self.details:
            parts.append(f"Details: {self.details}")
        if self.cause:
            parts.append(f"Caused by: {type(self.cause).__name__}: {self.cause}")
        return " | ".join(parts)

    def full_traceback(self) -> str:
        """Get the full traceback as a string."""
        if self.traceback_str:
            return f"{self}\n\nOriginal traceback:\n{self.traceback_str}"
        return str(self)

    def to_dict(self) -> dict:
        """Convert exception to dictionary for logging/display."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
            "cause": str(self.cause) if self.cause else None,
            "traceback": self.traceback_str,
        }


# =============================================================================
# API Errors
# =============================================================================


class APIError(SoundchartsForecastError):
    """Base class for API-related errors."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        endpoint: str | None = None,
        details: Any = None,
        cause: Exception | None = None,
    ):
        self.status_code = status_code
        self.endpoint = endpoint
        super().__init__(message, details, cause)

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "status_code": self.status_code,
            "endpoint": self.endpoint,
        }


class AuthenticationError(APIError):
    """Raised when API authentication fails."""

    def __init__(self, message: str = "Authentication failed", details: Any = None, cause: Exception | None = None):
        super().__init__(message, status_code=401, details=details, cause=cause)

    @property
    def user_message(self) -> str:
        return (
            "🔐 Erreur d'authentification\n\n"
            "Vos identifiants API sont invalides ou expirés. "
            "Veuillez vérifier votre App ID et API Key."
        )


class RateLimitError(APIError):
    """Raised when API rate limit is exceeded."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: int | None = None,
        details: Any = None,
        cause: Exception | None = None,
    ):
        self.retry_after = retry_after
        super().__init__(message, status_code=429, details=details, cause=cause)

    @property
    def user_message(self) -> str:
        wait_msg = f" Réessayez dans {self.retry_after} secondes." if self.retry_after else ""
        return (
            f"⏳ Limite de requêtes atteinte\n\n"
            f"L'API Soundcharts a temporairement bloqué les requêtes.{wait_msg}"
        )


class NotFoundError(APIError):
    """Raised when a resource is not found."""

    def __init__(self, resource: str, identifier: str, details: Any = None, cause: Exception | None = None):
        self.resource = resource
        self.identifier = identifier
        message = f"{resource} not found: {identifier}"
        super().__init__(message, status_code=404, details=details, cause=cause)

    @property
    def user_message(self) -> str:
        return f"🔍 {self.resource} introuvable\n\nL'identifiant '{self.identifier}' n'existe pas."


class APIConnectionError(APIError):
    """Raised when connection to API fails."""

    def __init__(self, message: str = "Connection failed", details: Any = None, cause: Exception | None = None):
        super().__init__(message, status_code=None, details=details, cause=cause)

    @property
    def user_message(self) -> str:
        return (
            "🌐 Erreur de connexion\n\n"
            "Impossible de contacter l'API Soundcharts. "
            "Vérifiez votre connexion internet."
        )


# =============================================================================
# Data Errors
# =============================================================================


class DataError(SoundchartsForecastError):
    """Base class for data-related errors."""

    pass


class StorageError(DataError):
    """Raised when storage operations fail."""

    def __init__(self, operation: str, path: str | None = None, details: Any = None, cause: Exception | None = None):
        self.operation = operation
        self.path = path
        message = f"Storage {operation} failed"
        if path:
            message += f" for {path}"
        super().__init__(message, details, cause)

    @property
    def user_message(self) -> str:
        return (
            f"💾 Erreur de stockage\n\n"
            f"Opération '{self.operation}' échouée. "
            f"Vérifiez les permissions du dossier de données."
        )


class DataValidationError(DataError):
    """Raised when data validation fails."""

    def __init__(self, field: str, expected: str, got: Any, details: Any = None, cause: Exception | None = None):
        self.field = field
        self.expected = expected
        self.got = got
        message = f"Validation failed for '{field}': expected {expected}, got {type(got).__name__}"
        super().__init__(message, details, cause)


class InsufficientDataError(DataError):
    """Raised when there's not enough data for an operation."""

    def __init__(
        self,
        required: int,
        available: int,
        data_type: str = "data points",
        details: Any = None,
        cause: Exception | None = None,
    ):
        self.required = required
        self.available = available
        self.data_type = data_type
        message = f"Insufficient data: need {required} {data_type}, got {available}"
        super().__init__(message, details, cause)

    @property
    def user_message(self) -> str:
        return (
            f"📉 Données insuffisantes\n\n"
            f"Cette opération nécessite au moins {self.required} {self.data_type}, "
            f"mais seulement {self.available} sont disponibles."
        )


# =============================================================================
# Forecast Errors
# =============================================================================


class ForecastError(SoundchartsForecastError):
    """Base class for forecasting errors."""

    pass


class ModelTrainingError(ForecastError):
    """Raised when model training fails."""

    def __init__(self, message: str = "Model training failed", details: Any = None, cause: Exception | None = None):
        super().__init__(message, details, cause)

    @property
    def user_message(self) -> str:
        return (
            "🤖 Erreur d'entraînement\n\n"
            "Le modèle de prédiction n'a pas pu être entraîné. "
            "Essayez avec plus de données ou des paramètres différents."
        )


class PredictionError(ForecastError):
    """Raised when prediction fails."""

    def __init__(self, message: str = "Prediction failed", details: Any = None, cause: Exception | None = None):
        super().__init__(message, details, cause)

    @property
    def user_message(self) -> str:
        return (
            "🔮 Erreur de prédiction\n\n"
            "La génération des prédictions a échoué. "
            "Veuillez réessayer."
        )


# =============================================================================
# Validation Errors
# =============================================================================


class ValidationError(SoundchartsForecastError):
    """Raised when input validation fails."""

    def __init__(self, field: str, message: str, details: Any = None, cause: Exception | None = None):
        self.field = field
        full_message = f"Validation error for '{field}': {message}"
        super().__init__(full_message, details, cause)

    @property
    def user_message(self) -> str:
        return f"⚠️ Erreur de validation\n\nChamp '{self.field}': {self.message}"


# =============================================================================
# Helper Functions
# =============================================================================


def handle_api_error(status_code: int, message: str, endpoint: str | None = None, cause: Exception | None = None) -> APIError:
    """
    Create the appropriate APIError subclass based on status code.

    Args:
        status_code: HTTP status code
        message: Error message
        endpoint: API endpoint that failed
        cause: Original exception

    Returns:
        Appropriate APIError subclass instance
    """
    if status_code == 401:
        return AuthenticationError(message, cause=cause)
    elif status_code == 403:
        return AuthenticationError(f"Access forbidden: {message}", cause=cause)
    elif status_code == 404:
        return NotFoundError("Resource", endpoint or "unknown", message, cause=cause)
    elif status_code == 429:
        return RateLimitError(message, cause=cause)
    else:
        return APIError(message, status_code=status_code, endpoint=endpoint, cause=cause)


def format_error_for_ui(error: Exception) -> tuple[str, str | None]:
    """
    Format an exception for UI display.

    Args:
        error: The exception to format

    Returns:
        Tuple of (user_message, technical_details)
    """
    if isinstance(error, SoundchartsForecastError):
        if hasattr(error, "user_message"):
            # Include full traceback in technical details
            technical = error.full_traceback()
            return error.user_message, technical
        return str(error.message), error.full_traceback()
    
    # Generic error - get full traceback
    tb_str = ''.join(traceback.format_tb(error.__traceback__))
    technical = f"{type(error).__name__}: {error}\n\nTraceback:\n{tb_str}"
    
    return (
        "❌ Une erreur inattendue s'est produite\n\nVeuillez réessayer.",
        technical,
    )