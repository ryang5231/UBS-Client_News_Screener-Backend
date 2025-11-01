class AdvisoryError(Exception):
    """Base exception for advisory operations"""

    pass


class InvalidParameterError(AdvisoryError):
    """Raised when parameters are invalid or missing"""

    pass


class InvalidArticleFormatError(AdvisoryError):
    """Raised when article format is invalid"""

    pass
