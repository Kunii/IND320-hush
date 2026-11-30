"""Secrets for the data modules, from a local TOML file or Streamlit.

``.secrets/secrets.toml`` is the local source; on Streamlit Community Cloud the
same values arrive through ``st.secrets`` and are merged on top of it.
"""

import tomllib
import streamlit as st
from pathlib import Path
from typing import Any

class SecretManager:
    """Load secrets lazily and expose them by flat or dot-separated key."""

    def __init__(self, secrets_path: Path | str | None = None, local_priority: bool = False, path_redacted: bool = True) -> None:
        
        self._repo_root: Path = Path(__file__).parent.parent.parent # src/utils -> repo root
        self._secrets_path: Path = self._repo_root / ".secrets" # gitignored; never committed
        self._local_priority: bool = local_priority
        self._path_redacted: bool = path_redacted
        
        self._data: dict[str, Any] = {}
        
        self.file_path: Path = self._resolve_secrets_path(secrets_path)
        self._loaded: bool = False # lazy: nothing is read at import
        self._load_error: FileNotFoundError | None = None


    def _ensure_loaded(self) -> None:
        """Load the secrets once, on first use.

        Importing this module (directly or through ``mongo``) must not fail when
        no secrets exist: a page that needs a secret should raise where it is
        used, so Streamlit can render the error. The first failure is cached and
        re-raised, so a missing file is reported once, not on every access.
        """
        if self._loaded:
            return
        if self._load_error is not None:
            raise self._load_error
        try:
            self._load_secrets()
        except FileNotFoundError as error:
            self._load_error = error
            raise
        self._loaded = True
    
    
    def _resolve_secrets_path(self, secrets_path: Path | str | None = None) -> Path:
        """Return the secrets file path, echoing it unless the root is redacted."""
        
        if secrets_path is not None:
            file_path = Path(secrets_path)
            if self._path_redacted:
                print(f"Using secrets path: {str(file_path).replace(str(self._repo_root.parent), '[REDACTED]')}")
            else:
                print(f"Using secrets path: {file_path}")
        else:
            file_path = self._secrets_path / "secrets.toml"
            
            if self._path_redacted:
                print(f"No secrets path provided")
                print(f"Defaulting to: {str(file_path).replace(str(self._repo_root.parent), '[REDACTED]')}")
            else:
                print(f"No secrets path provided")
                print(f"Defaulting to: {file_path}")
        
        return file_path


    def _load_secrets(self) -> None:
        """Read the local TOML and merge ``st.secrets`` on top of it."""

        self._data = {}

        if self.file_path.exists():
            with open(self.file_path, "rb") as f:
                self._data = tomllib.load(f)
        else:
            print(f"Local secrets file not found at: {self.file_path}")

        try: # Streamlit Cloud has no local file; there st.secrets is the only source
            sl_dict = {k: v for k, v in st.secrets.items()}
            if sl_dict:
                self._data = self._merge_secrets(sl_dict)
                print("Loaded secrets from Streamlit & merged with local secrets.")
        # StreamlitSecretNotFoundError subclasses FileNotFoundError, so plain
        # Python (notebook, CLI) falls through here instead of failing.
        except (FileNotFoundError, KeyError, RuntimeError):
            pass

        if not self._data:
            raise FileNotFoundError(
                "No secrets found. Provide .secrets/secrets.toml locally or "
                "configure the secrets in Streamlit."
            )

    
    def _merge_secrets(self, streamlit_secrets: dict[str, Any]) -> dict[str, Any]:
        """Return local secrets with the Streamlit values merged over them.
        
        ``local_priority`` keeps a local value when both define the same key.
        """
        
        print(f"Merging secrets with local priority: {self._local_priority}")
        merged = self._data.copy()
        
        for key, value in streamlit_secrets.items():
            if self._local_priority and key in merged:
                continue # local wins
            
            merged[key] = value
        
        return merged

    def unpack_nested_dicts(self, unpack_dict: dict) -> dict:
        """Return ``unpack_dict`` flattened to dot-separated keys."""
        
        flat_dict = {}
        
        for key, value in unpack_dict.items():
            
            if isinstance(value, dict):
                nested_flat = self.unpack_nested_dicts(value)
                
                for sub_key, sub_value in nested_flat.items():
                    flat_dict[f"{key}.{sub_key}"] = sub_value
                    
            else:
                flat_dict[key] = value
        
        return flat_dict

    def get(self, key:str, default: Any = None) -> Any:
        """Return the secret named ``key`` (flat or dotted), else ``default``."""
        
        self._ensure_loaded()
        return self._data.get(key, self.unpack_nested_dicts(self._data).get(key, default))
    
    def get_required(self, key:str) -> Any:
        """Return the secret named ``key``; raise ``KeyError`` when it is absent."""
        value = self.get(key)
        
        if value is None:
            raise KeyError(f"Required secret not found: {key}")
        
        return value


    def dump_secrets_raw(self) -> None:
        """Debug only: print every loaded secret, nested dicts included, to stdout."""
        
        print("Loaded Secrets (Raw):")
        
        self._ensure_loaded()
        for key, value in self._data.items():
            print(f"    {key}: {value}")
    
    
    def dump_secrets(self) -> None:
        """Debug only: print every loaded secret, flattened, to stdout."""
        
        print("Loaded Secrets (Unpacked):")

        self._ensure_loaded()
        for key, value in self.unpack_nested_dicts(self._data).items():
                print(f"    {key}: {value}")
    
secrets = SecretManager() # module-level singleton shared by the data modules
