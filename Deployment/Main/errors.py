class FileError(Exception):
    """Custom exception for files which cannot be processed due to invalid frequency or missing channels."""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


class UserInputError(Exception):
    """Custom exception for display and all files from different patients"""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


class PredictionError(Exception):
    """Custom exception for unexpected errors which occured due to processing."""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)

class NotAutoscore(Exception):
    """Exception when autoscore is not by the auto-scoring software."""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)
