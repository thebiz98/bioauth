"""Exception hierarchy. Entry points map every one of these to exit code 1."""


class BioauthError(Exception):
    """Base class for all bioauth errors."""


class ConfigError(BioauthError):
    """Configuration is missing, malformed, out of range or unsafe."""


class DeviceUnavailable(BioauthError):
    """A camera or reader could not be opened."""


class TemplateError(BioauthError):
    """A stored template is missing, corrupt or unsafe to load."""


class PolicyDenied(BioauthError):
    """PolicyGate refused to run biometric authentication."""
